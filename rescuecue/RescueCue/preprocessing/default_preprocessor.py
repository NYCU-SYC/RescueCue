#    Copyright 2020 Division of Medical Image Computing, German Cancer Research Center (DKFZ), Heidelberg, Germany
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.
# Adapted from MIC-DKFZ/nnUNet for RescueCue. See LICENSE.nnUNet (Apache-2.0).
# Normalize each channel over the full field before resizing in-plane.
from typing import Union

import numpy as np
from nnunetv2.preprocessing.preprocessors.default_preprocessor import DefaultPreprocessor as BasePreprocessor
from nnunetv2.utilities.plans_handling.plans_handler import ConfigurationManager, PlansManager

from .full_fov_geometry import FULL_FOV_POLICY, fixed512_geometry
from .resampling import resample_data_or_seg_to_shape

# Only used when loading a Student trained with the archived crop geometry.
CROPPED_POLICY = "precontrast_crop_fixed_spacing_v1"
CROPPED_SPACING = (2.993371, 0.468756, 0.468756)


def cropped_geometry(shape, spacing):
    target = np.asarray(CROPPED_SPACING, dtype=float)
    new_shape = np.maximum(1, np.rint(np.asarray(shape) * np.asarray(spacing) / target).astype(int))
    return new_shape, target


def precontrast_bbox(data):
    from nnunetv2.preprocessing.cropping.cropping import create_nonzero_mask
    support = create_nonzero_mask(data[:2])
    if not support.any():
        raise ValueError("Empty T1W/T2W support")
    bounds = []
    for axis in range(3):
        indices = np.flatnonzero(support.any(axis=tuple(i for i in range(3) if i != axis)))
        bounds.append([int(indices[0]), int(indices[-1]) + 1])
    return bounds


def resample(configuration, kind, array, shape, spacing, target_spacing):
    """Use the v6 resampler with the original per-operation plan arguments."""
    key = 'resampling_fn_' + kind
    if configuration.configuration[key] != 'resample_data_or_seg_to_shape':
        raise ValueError('Unexpected resampling function')
    return resample_data_or_seg_to_shape(array, shape, spacing, target_spacing,
                                         **configuration.configuration[key + '_kwargs'])


class DefaultPreprocessor(BasePreprocessor):
    def run_case_npy(self, data: np.ndarray, seg: Union[np.ndarray, None], properties: dict,
                     plans_manager: PlansManager, configuration_manager: ConfigurationManager,
                     dataset_json: Union[dict, str]):
        # let's not mess up the inputs!
        data = data.astype(np.float32, copy=True)
        if seg is not None:
            assert data.shape[1:] == seg.shape[1:], "Shape mismatch between image and segmentation. Please fix your dataset and make use of the --verify_dataset_integrity flag to ensure everything is correct"
            seg = np.copy(seg)

        has_seg = seg is not None

        # apply transpose_forward, this also needs to be applied to the spacing!
        data = data.transpose([0, *[i + 1 for i in plans_manager.transpose_forward]])
        if seg is not None:
            seg = seg.transpose([0, *[i + 1 for i in plans_manager.transpose_forward]])
        original_spacing = [properties['spacing'][i] for i in plans_manager.transpose_forward]

        shape = data.shape[1:]
        properties['shape_before_cropping'] = shape
        policy = configuration_manager.configuration['spatial_preprocessing']
        if policy == FULL_FOV_POLICY:
            bbox = [[0, int(n)] for n in shape]
            new_shape, target_spacing = fixed512_geometry(shape, original_spacing)
        elif policy == CROPPED_POLICY:
            bbox = precontrast_bbox(data)
            region = (slice(None), *(slice(lo, hi) for lo, hi in bbox))
            data = data[region].copy()
            if seg is not None:
                seg = seg[region].copy()
            new_shape, target_spacing = cropped_geometry(data.shape[1:], original_spacing)
        else:
            raise ValueError("Unknown preprocessing geometry")
        properties['bbox_used_for_cropping'] = bbox
        properties['shape_after_cropping_and_before_resampling'] = data.shape[1:]
        properties['spatial_preprocessing'] = policy
        properties['spacing_after_resampling'] = target_spacing.tolist()
        properties['shape_after_resampling'] = new_shape.tolist()
        if seg is None:
            seg = np.where(np.any(data != 0, axis=0), 0, -1)[None].astype(np.int8)

        # normalize
        # normalization MUST happen before resampling or we get huge problems with resampled nonzero masks no
        # longer fitting the images perfectly!
        data = self._normalize(data, seg, configuration_manager,
                               plans_manager.foreground_intensity_properties_per_channel)

        # print('current shape', data.shape[1:], 'current_spacing', original_spacing,
        #       '\ntarget shape', new_shape, 'target_spacing', target_spacing)
        old_shape = data.shape[1:]
        data = resample(configuration_manager, 'data', data, new_shape, original_spacing, target_spacing)
        seg = resample(configuration_manager, 'seg', seg, new_shape, original_spacing, target_spacing)
        if self.verbose:
            print(f'old shape: {old_shape}, new_shape: {new_shape}, old_spacing: {original_spacing}, '
                  f'new_spacing: {target_spacing}, fn_data: resample_data_or_seg_to_shape')

        # if we have a segmentation, sample foreground locations for oversampling and add those to properties
        if has_seg:
            # reinstantiating LabelManager for each case is not ideal. We could replace the dataset_json argument
            # with a LabelManager Instance in this function because that's all its used for. Dunno what's better.
            # LabelManager is pretty light computation-wise.
            label_manager = plans_manager.get_label_manager(dataset_json)
            collect_for_this = label_manager.foreground_regions if label_manager.has_regions \
                else label_manager.foreground_labels

            # when using the ignore label we want to sample only from annotated regions. Therefore we also need to
            # collect samples uniformly from all classes (incl background)
            if label_manager.has_ignore_label:
                collect_for_this.append(label_manager.all_labels)

            # no need to filter background in regions because it is already filtered in handle_labels
            # print(all_labels, regions)
            properties['class_locations'] = self._sample_foreground_locations(seg, collect_for_this,
                                                                                   verbose=self.verbose)
            seg = self.modify_seg_fn(seg, plans_manager, dataset_json, configuration_manager)
        if np.max(seg) > 127:
            seg = seg.astype(np.int16)
        else:
            seg = seg.astype(np.int8)
        return data, seg
