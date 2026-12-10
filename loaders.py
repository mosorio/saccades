import os
from copy import deepcopy
import gc
from itertools import product
import random
import numpy as np
import pandas as pd
import xarray as xr
import torch
from torch.utils.data import TensorDataset, DataLoader, Dataset

from datasets.curriculum_paths import build_curriculum_filename, resolve_active_n_total_values


class ResampledTensorDataset(Dataset):
    """Drop-in analogue of torch.utils.data.TensorDataset for --coverage_resamples > 1: tensors
    at `resampled_indices` carry an extra 'resample' axis right after the batch axis (N, R, ...);
    every access independently picks one resample index (random.randrange -- not torch's RNG, so
    it doesn't interact with DataLoader worker seeding) for those tensors only. Tensors not in
    resampled_indices are indexed normally (N, ...). Output tuple order matches the input
    `tensors` order exactly, so a call site can swap TensorDataset(*tensors) for
    ResampledTensorDataset(tensors, resampled_indices) with no other changes needed downstream."""

    def __init__(self, tensors, resampled_indices, deterministic=False):
        """deterministic=True (eval loaders): pick idx % n_resamples -- a fixed, stable resample
        per example every access, instead of a fresh random one. Without this, the same test set
        would score differently run to run (and epoch to epoch) purely from which of the N
        resamples happened to get drawn, not from any real change in the model -- the reference's
        own partial-coverage evaluation sets use one fixed exclusion per scene for exactly this
        reason (dorsal/defaults.py's eval_pool_n_sets=1)."""
        self.tensors = list(tensors)
        self.resampled_indices = set(resampled_indices)
        self.n = self.tensors[0].shape[0]
        self.n_resamples = self.tensors[next(iter(self.resampled_indices))].shape[1]
        self.deterministic = deterministic

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        r = (idx % self.n_resamples) if self.deterministic else random.randrange(self.n_resamples)
        return tuple(
            t[idx, r] if i in self.resampled_indices else t[idx]
            for i, t in enumerate(self.tensors)
        )


def get_dataset(size, shapes_set, config, lums, solarize, pair_group):
    """If specified dataset already exists, load it.
    """
    noise_level = config.noise_level
    # min_pass_count = config.min_pass
    # max_pass_count = config.max_pass
    # pass_count_range = (min_pass_count, max_pass_count)
    min_num = config.min_num
    max_num = config.max_num
    num_range = (min_num, max_num)
    shape_input = config.shape_input
    same = config.same
    shapes = ''.join([str(i) for i in shapes_set])
    if 'glimpsing' in config.model_type:
        n_glimpses = 'nogl'
    elif config.n_glimpses is not None:
        n_glimpses = f'{config.n_glimpses}_' 
    else:
        n_glimpses = ''
    # solarize = config.solarize

    # fname = f'toysets/toy_dataset_num{min_num}-{max_num}_nl-{noise_level}_diff{min_pass_count}-{max_pass_count}_{shapes_set}_{size}{tet}.pkl'
    # fname_notet = f'toysets/toy_dataset_num{min_num}-{max_num}_nl-{noise_level}_diff{min_pass_count}-{max_pass_count}_{shapes_set}_{size}'
    # samee = 'same' if same else ''
    if config.same or config.distinctive == 0:
        shape_distinctiveness = 'same'
    elif config.mixed:
        shape_distinctiveness = 'mixed'
    elif config.distinctive ==0.3:
        shape_distinctiveness = 'distinct-0.3'
    elif config.distinctive == 0.6:
        shape_distinctiveness = 'distinct-0.6'
    else:
        shape_distinctiveness = ''
    challenge = '_' + config.challenge if config.challenge != '' else ''
    # distract = '_distract' if config.distract else ''
    solar = 'solarized_' if solarize else ''
    if 'logpolar' in config.shape_input:
        transform = 'logpolar_'
    elif 'polar' in config.shape_input:
        transform = 'polar_'
    else:
        transform = 'gw6_'
    if config.transform:
        transform += '-rotated'
    policy = config.policy
    # fname = f'toysets/toy_dataset_num{min_num}-{max_num}_nl-{noise_level}_diff{min_pass_count}-{max_pass_count}_{shapes}{samee}{challenge}_grid{config.grid}_{solar}{n_glimpses}{size}.pkl'
    # fname_gw = f'toysets/toy_dataset_num{min_num}-{max_num}_nl-{noise_level}_diff{min_pass_count}-{max_pass_count}_{shapes}{samee}{challenge}_grid{config.grid}_lum{lums}_gw6_{solar}{n_glimpses}{size}.pkl'
    # fname_gw = f'toysets/num{min_num}-{max_num}_nl-{noise_level}_{shapes}{samee}{challenge}_grid{config.grid}_policy-{policy}_lum{lums}_gw6_{solar}{n_glimpses}{size}.pkl'
    # fname_gw = f'toysets/num{min_num}-{max_num}_nl-{noise_level}_{shapes}{samee}{challenge}_grid{config.grid}_policy-{policy}_lum{lums}_{transform}{n_glimpses}{size}.pkl'
    # fname_gw = f'toysets/num{min_num}-{max_num}_nl-{noise_level}_{shapes}{samee}{challenge}_grid{config.grid}_policy-{policy}_lum{lums}_{transform}{n_glimpses}{size}.nc'
    datadir = 'datasets/image_sets_min_max'
    base = f"{datadir}/num{min_num}-{max_num}_nl-{noise_level}_{shapes}{shape_distinctiveness}{challenge}"
    if pair_group is not None:
        base += f"_pair-{pair_group}"
    fname_gw = f"{base}_grid{config.grid}_policy-{policy}_lum{lums}_{transform}{n_glimpses}{size}"
    
    if os.path.exists(fname_gw + '.nc'):
        print(f'Loading saved dataset {fname_gw}')
        # data = pd.read_pickle(fname_gw)
        data = xr.open_dataset(fname_gw + '.nc')
    # elif os.path.exists(fname):
    #     print(f'Loading saved dataset {fname}')
    #     data = pd.read_pickle(fname)
    else:
        transform = 'logpolar_'
        fname_gw = f"{base}_grid{config.grid}_policy-{policy}_lum{lums}_{transform}{n_glimpses}{size}"
        #fname_gw = f'{datadir}/num{min_num}-{max_num}_nl-{noise_level}_{shapes}{shape_distinctiveness}_pair-{pair_group}_grid{config.grid}_policy-{policy}_lum{lums}_{transform}{n_glimpses}{size}'
        if os.path.exists(fname_gw + '.nc'):
            print(f'Loading saved dataset {fname_gw}')
            data = xr.open_dataset(fname_gw + '.nc')
        elif config.whole_image:
            transform = 'polar_'
            fname_gw = f"{base}_grid{config.grid}_policy-{policy}_lum{lums}_{transform}{n_glimpses}{size}"
            #fname_gw = f'{datadir}/num{min_num}-{max_num}_nl-{noise_level}_{shapes}{shape_distinctiveness}_pair-{pair_group}_grid{config.grid}_policy-{policy}_lum{lums}_{transform}{n_glimpses}{size}'
            if os.path.exists(fname_gw + '.nc'):
                print(f'Loading saved dataset {fname_gw}')
                data = xr.open_dataset(fname_gw + '.nc')
        else:
            print(f'{fname_gw}.nc does not exist. Exiting.')
            raise FileNotFoundError

    data['filename'] = fname_gw

    return data


def get_curriculum_dataset(config, dataset_split, test_condition=None):
    """Load a curriculum-mode dataset .nc file written by datasets/dataset_generator.py.

    Reconstructs the exact filename the generator used, from the same CLI settings
    (see datasets/curriculum_paths.py -- the single shared source of truth for the naming
    scheme, so this can never silently drift from what the generator actually wrote).
    """
    distinctive = 0 if config.same else config.distinctive
    if distinctive == 0:
        distinctiveness = 'same'
    elif distinctive == 0.3:
        distinctiveness = 'distinct-0.3'
    elif distinctive == 0.6:
        distinctiveness = 'distinct-0.6'
    else:
        distinctiveness = ''

    challenge = f'_{config.challenge}' if config.challenge != '' else ''

    if config.polar:
        transform = 'logpolar_' if config.scaling == 'log' else 'polar_'
    else:
        transform = f'gw{config.glimpse_wid}_'
    if config.transform:
        transform += '-rotated'

    shapes = ''.join(config.shapestr)

    if config.no_glimpse:
        n_glimpses = 'nogl'
    elif config.n_glimpses is not None:
        n_glimpses = f'{config.n_glimpses}_'
    else:
        n_glimpses = ''

    trunc = 'trunc' if config.truncate else ''
    logscale = '_logscale' if config.logscale else ''
    revisit = '_revisitwr' if getattr(config, 'revisit_with_replacement', False) else ''
    multifield = '_multifield' if getattr(config, 'symbolic_target_format', 'flat') == 'multifield' else ''
    coverage = f'_covpartial{config.coverage_f_max}' if getattr(config, 'coverage', 'full') == 'partial' else ''
    variable_t = '_varT' if getattr(config, 'timesteps', 'fixed') == 'variable' else ''
    coverage_resamples = (
        f'_covresamp{config.coverage_resamples}'
        if getattr(config, 'coverage', 'full') == 'partial' and getattr(config, 'coverage_resamples', 1) > 1
        else ''
    )

    active_n_total_values = resolve_active_n_total_values(
        config.train_n_total_values_list, config.test_n_total_values_list,
        dataset_split, test_condition,
    )
    fname = build_curriculum_filename(
        curriculum=config.curriculum,
        dataset_split=dataset_split,
        test_condition=test_condition if dataset_split == 'test' else '',
        active_n_total_values=active_n_total_values,
        noise_level=config.noise_level,
        shapes=shapes,
        distinctiveness=distinctiveness,
        challenge=challenge,
        grid=config.grid,
        policy=config.policy,
        luminances=config.luminances,
        transform=transform,
        n_glimpses=n_glimpses,
        size=config.curriculum_train_size if dataset_split == 'train' else config.curriculum_test_size,
        trunc=trunc,
        logscale=logscale,
        revisit=revisit,
        multifield=multifield,
        coverage=coverage,
        variable_t=variable_t,
        coverage_resamples=coverage_resamples,
    )

    if not os.path.exists(fname + '.nc'):
        raise FileNotFoundError(f'Curriculum dataset not found: {fname}.nc')
    print(f'Loading curriculum dataset {fname}')
    data = xr.open_dataset(fname + '.nc')
    data['filename'] = fname
    return data


def get_loader(dataset, config, batch_size=None, gaze=None, is_train=True):
    """Prepare torch DataLoader. is_train=False (eval/test loaders): with --coverage_resamples > 1,
    pick a fixed resample per example instead of a fresh random one every access, so repeated
    evaluation of the same model gives the same number (see ResampledTensorDataset)."""
    train_on = config.train_on
    shape_format = config.shape_input
    model_type = config.model_type
    target_type = config.target_type
    n_glimpses = config.n_glimpses
    convolutional = True if config.model_type in ['cnn', 'bigcnn'] else False
    misalign = config.misalign
    nex = len(dataset.image)
    image_height, image_width= dataset['noised_image'].values[0].shape
    # image_width = dataset.image_width
    # image_height = dataset.image_height
    half_idx = list(range(nex))  # for mixed datasets with half free half fixed
    random.shuffle(half_idx)

    ### NUMBER LABEL ###
    if config.task_type in ['min', 'max']:  # relational enumeration tasks.   and config.head == 'relational'
        num_field = 'numerosity_min' if config.task_type == 'min' else 'numerosity_max'
        count_num = torch.tensor(dataset[num_field].values).long().to(config.device)
        dist_num = torch.zeros_like(count_num).long().to(config.device)
    elif config.count_mode =='total': # config.head == 'counting' and
        print('Using numerosity_target as count target')
        count_num = torch.tensor(dataset['numerosity_target'].values).long().to(config.device)
        dist_num = torch.zeros_like(count_num).long().to(config.device)
        # print("count_num", count_num[:10])
        # print('count_num shape:', count_num.shape)
        # print(count_num)

    elif config.head == 'counting' and config.count_mode =='per_shape':
        print('Using shape_hist as count target')
        count_num = torch.tensor(dataset['shape_hist'].values[:,config.train_shapes]).long().to(config.device) #[:,1:config.max_num+2]
        dist_num = torch.zeros_like(count_num).long().to(config.device)
        # print("count_num", count_num[:10])
        # print("count_num shape:", count_num.shape)
    # elif config.task_type == 'count':
    #     count_num = torch.tensor(dataset['numerosity_target'].values).long().to(config.device)
    #     dist_num = torch.zeros_like(count_num).long().to(config.device)
    elif target_type == 'all':
        total_num = np.sum(dataset['locations'].values, axis=1)
        target = torch.tensor(total_num).long().to(config.device)
        count_num = target
        if 'numerosity_dist' in dataset:
            dist_num = torch.tensor(dataset['numerosity_dist'].values).long().to(config.device)
        else:
            notA = np.sum(dataset['locations_to_count'].values, axis=1)
            dist_num = torch.tensor(count_num - notA).long().to(config.device)
    elif 'unique' in config.challenge:
        count_num = torch.tensor(dataset['num_unique'].values).long().to(config.device)
        dist_num = torch.zeros_like(count_num).long().to(config.device)
    else:
        if 'numerosity_dist' in dataset:
            count_num = torch.tensor(dataset['numerosity_target'].values).long().to(config.device)
            dist_num = torch.tensor(dataset['numerosity_dist'].values).long().to(config.device)
        else:
            count_num = torch.tensor(dataset['numerosity'].values).long().to(config.device)
            dist_num = torch.zeros_like(count_num).long().to(config.device)
    # Number labels should start at zero
    #if config.task_type in ['min', 'max']:
    if  config.task_type in ['min', 'max']: #config.head == 'relational' and
        min_label = count_num.min()
        count_num = count_num - min_label
        print(f'Adjusted count_num labels to start at 0 by subtracting min label {min_label}. New range {count_num.min()}-{count_num.max()}')
        rel_classes = int(count_num.max().item() + 1)
        print(f'Number of relative classes: {rel_classes}')
        config.rel_output_size = rel_classes    # stash for model construction
    elif config.head == 'relational' or (config.head == 'counting' and config.count_mode =='total'):
        count_num -= config.min_num

    ### INTEGRATION SCORE ###
    # pass_count = torch.tensor(dataset['pass_count'].values).float().to(config.device)
    pass_count = torch.zeros_like(count_num).float().to(config.device)
    
    ### SHAPE LABEL ###
    # dataset['shape1'] = dataset['shape']
    # shape_array = dataset['shape'].values
    multifield_active = getattr(config, 'symbolic_target_format', 'flat') == 'multifield'
    # --coverage_resamples > 1: 'xy_coords_resamples' (and the matching symbolic_shape(_multifield)
    # _resamples fields) carry an extra 'resample' axis right after the image axis -- a finite
    # precomputed pool of independently-drawn glimpse sequences of the same scene (see
    # dataset_generator.py's generate_one_example). ResampledTensorDataset below picks one
    # index at random per access, approximating re-drawing the partial-coverage exclusion set
    # and glimpse order every epoch within this project's generate-once architecture.
    resamples_active = (
        getattr(config, 'coverage', 'full') == 'partial'
        and getattr(config, 'coverage_resamples', 1) > 1
        and 'xy_coords_resamples' in dataset
    )
    if multifield_active:
        assert not config.sort, "config.sort is not supported together with --symbolic_target_format=multifield"
        mf_field = 'symbolic_shape_multifield_resamples' if resamples_active else 'symbolic_shape_multifield'
        mf_array = dataset[mf_field].values  # (image, [resample,] glimpse, field, character)
        if resamples_active:
            nex_mf, n_res_mf, n_gl_mf, n_fields_mf, n_char_mf = mf_array.shape
            shape_array = mf_array.reshape(nex_mf, n_res_mf, n_gl_mf, n_fields_mf * n_char_mf)
        else:
            nex_mf, n_gl_mf, n_fields_mf, n_char_mf = mf_array.shape
            shape_array = mf_array.reshape(nex_mf, n_gl_mf, n_fields_mf * n_char_mf)
    elif 'human' in shape_format:
        try:
            shape_array = dataset['symbolic_shape_humanlike'].values
        except:
            print('Shape vector incorrect. Be sure youre not using it')
            shape_array = dataset['symbolic_shape'].values
    else:
        assert not (resamples_active and config.sort), "config.sort is not supported together with --coverage_resamples"
        shape_array = dataset['symbolic_shape_resamples'].values if resamples_active else dataset['symbolic_shape'].values
    if config.sort:
        shape_arrayA = shape_array[:, :, 0] # Distractor
        shape_array_rest = shape_array[:, :, 1:] # Everything else
        shape_array_rest.sort(axis=-1) # ascending order
        shape_array_rest = shape_array_rest[:, :, ::-1] # descending order
        if config.same:
            shape_array_rest = shape_array_rest[:, :, :1] # first only becaue only one kind of shape
        shape_array =  np.concatenate((np.expand_dims(shape_arrayA, axis=2), shape_array_rest), axis=2)
    # shape_array /= shape_array.max() # -log distances scaled to  0-1
    # if shape_array.max() > 1:
    #     # really only want this to happen if logscaled proximities, 
    #     shape_array /= 11.340605
    shape_label = torch.tensor(shape_array).float().to(config.device)

    ### MAP LABEL ###
    # true_loc = torch.tensor(dataset['locations']).float().to(config.device)
    if config.head in ('counting', 'map'):
        print('Using one-hot version of locations_class_index as count map target')
        loc_idx = torch.tensor(dataset['locations_class_index'].values).long()  # [B, grid]
        loc_idx[loc_idx == 9] = 8    # map index 9 to 8

        # print('loc_idx:', loc_idx[0])
        # print('loc_idx shape:', loc_idx.shape)
        #   0 -> absence (no shape), 1..S -> shape IDs 
        n_shapes = (loc_idx.max().item())
        #mask = (loc_idx > 0)                                   # True where a shape exists
        #shape_ids = torch.clamp(loc_idx - 1, min=0)            # shift so shape 1→0, etc.
        one_hot = torch.nn.functional.one_hot(loc_idx, num_classes=n_shapes+1).float()  # [B, grid, n_shapes]
        #one_hot *= mask.unsqueeze(-1).float()                          # zero out background
        per_shape_map = one_hot.permute(0, 2, 1)                       # [B, n_shapes, grid]
        # print('per_shape_map shape:', per_shape_map.shape)
        # print('count_loc:', per_shape_map[0])
        count_loc = per_shape_map          
        all_loc = per_shape_map.clone()   

    # if config.head == 'counting':
    #     print('Using per-image present-shape maps')
    #     loc_idx = torch.tensor(dataset['locations_class_index'].values).long()  # [B, grid]
    #     print('loc_idx:', loc_idx[0])
    #     mask = (loc_idx > 0)                                                   # True where a shape exists
    #     grid = loc_idx.shape[-1]

    #     per_sample_maps = []
    #     n_present = []

    #     for sample_ids, sample_mask in zip(loc_idx, mask):
    #         present_shapes = torch.unique(sample_ids[sample_mask])
    #         present_shapes = present_shapes[present_shapes > 0]                # drop background

    #         shape_maps = []
    #         for sid in present_shapes:
    #             shape_maps.append((sample_ids == sid).float())

    #         per_sample_maps.append(torch.stack(shape_maps, dim=0))            # [n_present_i, grid]
    #         n_present.append(len(shape_maps))

    #     max_present = max(n_present)
    #     per_shape_map = torch.zeros((len(per_sample_maps), max_present, grid), dtype=torch.float32)
    #     for i, sample_map in enumerate(per_sample_maps):
    #         per_shape_map[i, :sample_map.size(0), :] = sample_map

    #     per_shape_map = per_shape_map.to(config.device)
    #     count_loc = per_shape_map
    #     print('count_loc:', count_loc[0])
    #     all_loc = per_shape_map.clone()

    elif config.task_type in ['min', 'max']:
        loc_field = 'locations_class_min' if config.task_type == 'min' else 'locations_class_max'
        # loc_field = 'locations_class_index'  # using index map instead of one hot class map
        locations_class = dataset[loc_field].values.astype(np.float32)
        count_loc = torch.tensor(locations_class).float().to(config.device)
        all_loc = count_loc.clone()
    elif 'locations_count' in dataset:
        print('Using locations_count as count map target')
        count_loc = torch.tensor(dataset['locations_count'].values).float().to(config.device)
        dist_loc = torch.tensor(dataset['locations_distract'].values).float().to(config.device)
        all_loc = torch.tensor(dataset['locations'].values).float().to(config.device)
        true_loc = (all_loc, count_loc)
    elif 'locations_to_count' in dataset:
        count_loc = torch.tensor(dataset['locations_to_count'].values).float().to(config.device)
        all_loc = torch.tensor(dataset['locations'].values).float().to(config.device)
    else:
        all_loc = torch.tensor(dataset['locations'].values).float().to(config.device)
        count_loc = all_loc
    
    if target_type == 'all':
        count_loc = all_loc

    object_coords_array = np.array(dataset['object_coords'].values.tolist(), dtype=np.float32)
    object_coords = torch.tensor(object_coords_array).float().to(config.device)

    shape_map_array = dataset['locations_class_index'].values.astype(np.int64)
    shape_map = torch.tensor(shape_map_array).long().to(config.device)

    locations_min_array = dataset['locations_class_min'].values.astype(np.float32)
    locations_class_min = torch.tensor(locations_min_array).float().to(config.device)

    locations_max_array = dataset['locations_class_max'].values.astype(np.float32)
    locations_class_max = torch.tensor(locations_max_array).float().to(config.device)

    numerosity_min_tensor = torch.tensor(dataset['numerosity_min'].values).long().to(config.device)
    numerosity_max_tensor = torch.tensor(dataset['numerosity_max'].values).long().to(config.device)

    ### REAL GLIMPSE COUNT ###
    # --timesteps=variable pads every sequence to n_glimpses by repeating the last real glimpse
    # (dataset_generator.py); trainers.py needs the real, pre-padding count to read the map out at
    # the true stopping point instead of always the last (possibly many-times-repeated) step.
    if 'n_real_glimpses' not in dataset:
        # --timesteps=fixed, or a dataset generated before this field existed: every sequence is
        # already full-length, so the real stopping point is simply the last index.
        n_real_glimpses_array = np.full((dataset.sizes['image'],), config.n_glimpses, dtype=np.int64)
        if resamples_active:
            n_real_glimpses_array = np.tile(n_real_glimpses_array[:, None], (1, dataset.sizes['resample']))
    elif resamples_active and 'n_real_glimpses_resamples' in dataset:
        n_real_glimpses_array = dataset['n_real_glimpses_resamples'].values.astype(np.int64)  # (image, resample)
    elif resamples_active:
        base = dataset['n_real_glimpses'].values.astype(np.int64)
        n_real_glimpses_array = np.tile(base[:, None], (1, dataset.sizes['resample']))
    else:
        n_real_glimpses_array = dataset['n_real_glimpses'].values.astype(np.int64)
    n_real_glimpses = torch.tensor(n_real_glimpses_array).long().to(config.device)

    ### IMAGE INPUT ###
    if config.whole_image:
        image_array = dataset['noised_image'].values
        if convolutional:
            image_input = torch.tensor(image_array).float().to(config.device)
            image_input = torch.unsqueeze(image_input, 1)  # 1 channel
        else:  # flatten
            nex, h, w = image_array.shape
            image_array = image_array.reshape(nex, -1)
            image_input = torch.tensor(image_array).float().to(config.device)
    else: # only create the separate inputs for the two streams if a two stream model
        ### PIXEL/SHAPE INPUT ###
        # Don't normalize if you want to test transfer to OOD luminance values
        # TODO this is a bit messy and at risk of developing a bug
        if train_on == 'both' or train_on =='shape':
            if shape_format == 'noise':
                glimpse_array = dataset['noi_glimpse_pixels'].values
                # glimpse_array -= glimpse_array.min()
                # glimpse_array /= glimpse_array.max()
                print(f'pixel range: {glimpse_array.min()}-{glimpse_array.max()}')
                shape_input = torch.tensor(glimpse_array).float().to(config.device)
            elif 'symbolic' in shape_format: # symbolic shape input
                if 'ghost' in shape_format:
                    # remove distractor shape
                    shape_array[:, :, 0] = 0
                shape_input = torch.tensor(shape_array).float().to(config.device)
                # print('shape_input shape', shape_input.shape)
            elif shape_format == 'onehot':
                onehot_array = dataset['glimpse_shape_onehot'].values   # [N, T, num_shapes]
                shape_input = torch.tensor(onehot_array).float().to(config.device)
            elif 'logpolar' in shape_format:
                if 'centre' in shape_format or 'center' in shape_format or gaze=='fixed':
                    logpolar_centre = dataset['centre_fixation'].values
                    # logpolar_centre -= logpolar_centre.min()
                    # logpolar_centre /= logpolar_centre.max()
                    nex, h, w = logpolar_centre.shape
                    # As if repeating the same glimpse but without allocating that memory
                    shape_input = torch.tensor(logpolar_centre).unsqueeze(1).expand(nex, n_glimpses, h, w)
                elif 'human' in shape_format:
                    try:
                        glimpse_array = dataset['logpolar_pixels_humanlike'].values
                    except:
                        glimpse_array = dataset['humanlike_logpolar_pixels'].values
                        
                    nex, n_gl, h, w = glimpse_array.shape
                    assert n_glimpses == n_gl
                    print(f'pixel range: {glimpse_array.min()}-{glimpse_array.max()}')
                    shape_input = torch.tensor(glimpse_array)
                elif gaze=='free':
                    glimpse_array = dataset['logpolar_pixels'].values
                    # glimpse_array -= glimpse_array.min()
                    # glimpse_array /= glimpse_array.max()
                    nex, n_gl, h, w = glimpse_array.shape
                    assert n_glimpses == n_gl
                        
                    # glimpse_array -= glimpse_array.min()
                    # glimpse_array /= glimpse_array.max()
                    print(f'pixel range: {glimpse_array.min()}-{glimpse_array.max()}')
                    shape_input = torch.tensor(glimpse_array)

                elif gaze == 'mixed':
                    # Take one half free viewing, second half centre fixated
                    # select halves randomly so as to not indtroduce biases
                    
                    glimpse_array = dataset['logpolar_pixels'].values
                    # glimpse_array -= glimpse_array.min()
                    # glimpse_array /= glimpse_array.max()
                    nex, n_gl, h, w = glimpse_array.shape

                    assert n_glimpses == n_gl
                    free = glimpse_array[half_idx[::2]]
                    del glimpse_array
                    free = torch.tensor(free)
                    
                    # Fixed central fixation
                    logpolar_centre = dataset['centre_fixation'].values
                    # logpolar_centre -= logpolar_centre.min()
                    # logpolar_centre /= logpolar_centre.max()
                    fixed = logpolar_centre[half_idx[1::2]]
                    nex2, h, w = fixed.shape
                    del logpolar_centre
                    fixed = torch.tensor(fixed).unsqueeze(1).expand(nex2, n_glimpses, h, w)
                    
                    # Merge free and fixed
                    shape_input = torch.empty((nex, n_gl, h, w))
                    shape_input[half_idx[::2]] = free
                    shape_input[half_idx[1::2]] = fixed

                else:
                    glimpse_array = dataset['logpolar_pixels'].values
                    # glimpse_array -= glimpse_array.min()
                    # glimpse_array /= glimpse_array.max()
                    nex, n_gl, h, w = glimpse_array.shape
                    assert n_glimpses == n_gl
                    # glimpse_array -= glimpse_array.min()
                    # glimpse_array /= glimpse_array.max()
                    print(f'pixel range: {glimpse_array.min()}-{glimpse_array.max()}')
                    shape_input = torch.tensor(glimpse_array)
                    
                if 'unserial' in model_type:
                    shape_input = shape_input.float().reshape((nex, -1))
                # elif convolutional:
                #     shape_input = shape_input.unsqueeze(0)
                else:
                    shape_input = shape_input.float().view((nex, n_glimpses, -1))
        
        ### XY LOCATION INPUT ###
        if train_on == 'both' or train_on == 'xy':
            if config.place_code and 'human'  not in shape_format:
                coordinates = dataset['glimpse_coords_image'].values.astype(int) #  these are x (in [0]) then y (in [1])
                max_pixel_idx = max(image_width, image_height)
                coordinates[coordinates>=max_pixel_idx] = max_pixel_idx - 1 # bound
                # Sparse Tensor to Dense Tensor
                # # coordinates should be 4* nex where the 4 corresponds too nex, glimpse_no, x, y
                glimpse_idx = np.tile(range(n_glimpses), nex)
                image_idx = np.repeat(range(nex), n_glimpses)
                coordinates = np.concatenate((image_idx[:, np.newaxis], glimpse_idx[:, np.newaxis], coordinates.reshape((-1,2))), axis=1).T
                xy = torch.sparse_coo_tensor(coordinates, torch.ones((nex*n_glimpses)), (nex, n_glimpses, image_width, image_height))
                xy = xy.to_dense().view((nex, n_glimpses, -1)).float()
                
                # Sparse Tensor flattened - Can't give mixed sparse and dense dimensions so this didn't work. Need to index glimpse somewhow
                # flat = np.ravel_multi_index(coordinates.reshape(nex*n_glimpses, 2).T, dims=(image_width, image_height))
                # coordinates = np.concatenate((image_idx[:, np.newaxis], glimpse_idx[:, np.newaxis], flat[:, np.newaxis]), axis=1).T
                # xy = torch.sparse_coo_tensor(coordinates, torch.ones((nex*n_glimpses)), (nex, n_glimpses, image_width*image_height))
                # xy = xy.to_dense().to_sparse(sparse_dim=2)
                
                
                # Dense Tensor  - THIS IS TOO SLOW, faster to create as Sparse Tensor and then convert to dense if you want to stay in dense
                # xy_array = torch.zeros((nex, n_glimpses, image_height, image_width), dtype=torch.int8)
                # xy_array[:, :, coordinates[:,:,1], coordinates[:,:,0]] = 1
                # xy = torch.tensor(xy_array).view((nex, n_glimpses, -1)).float()

            else:
                if 'human' in shape_format:
                    try:
                        xy_array = dataset['glimpse_coords_humanlike'].values
                    except:
                        xy_array = dataset['humanlike_coords'].values
                else:
                    if 'no_covert' in gaze:
                        coords = dataset['glimpse_coords_scaled'].values
                        tile_shape = list(coords.shape)
                        tile_shape[-1] -= 1
                        if 'fixed' in gaze:
                            # just repeat the center coordinate over and over
                            xy_array = np.tile([image_width//2, image_height//2], tile_shape)
                        elif 'mixed' in gaze:
                            free = dataset['glimpse_coords_scaled'].values # scaled to [0, 1] from the pixel coordinates
                            fixed = np.tile([image_width//2, image_height//2], tile_shape)
                            xy_array = np.empty(coords.shape)
                            xy_array[half_idx[::2]] = free[half_idx[::2]]
                            xy_array[half_idx[1::2]] = fixed[half_idx[1::2]]
                    else:
                        xy_field = 'glimpse_coords_scaled_resamples' if resamples_active else 'glimpse_coords_scaled'
                        xy_array = dataset[xy_field].values # scaled to [0, 1] from the pixel coordinates
                if misalign:
                    # shuffle the sequence order of the glimpse positions so that they are misaligned with the glimpse contents
                    # shuffle each sequence separately so that the mapping is not consistent
                    # size should be nex, seq_len, 2
                    assert not resamples_active, "misalign is not supported together with --coverage_resamples"
                    for i in range(nex):
                        new_order = np.random.permutation(n_glimpses)
                        xy_array[i] = xy_array[i, new_order, :]
                        
                xy = torch.tensor(xy_array).float()
            if 'logpolar' not in shape_format:
                xy = xy.to(config.device)
            if 'unserial' in model_type:
                xy = xy.view((nex, -1))

    # Create merged input (or not)
    if config.whole_image:
        input = image_input
    elif train_on == 'xy':
        input = xy
    elif train_on == 'shape':
        input = shape_input
    elif train_on == 'both' and 'glimpsing' not in model_type :#and not config.place_code:
        input = torch.cat((xy, shape_input), dim=-1)
    
    # Get image IDs (for joining with activations later)
    index = torch.tensor(dataset.image.values).int()

    ### PREPARE LOADER ###
    
    # Include the index as image ID to be able to match to image metadata
    if config.whole_image:    
        dset = TensorDataset(index, input, count_num, dist_num, count_loc, pass_count)
    elif model_type == 'logpolar_glimpsing':
        dset = TensorDataset(index, image_input, xy, count_num, dist_num, count_loc, pass_count)
    elif 'unserial' in model_type:
        dset = TensorDataset(index, input, count_num, dist_num, count_loc, pass_count)
    # elif config.place_code:
    #     dset = TensorDataset(index, xy, shape_input, count_num, dist_num, count_loc, shape_label, pass_count)
    elif model_type == 'map2num_decoder':
        dset = TensorDataset(index, count_loc, count_num, dist_num, count_loc, pass_count)
    else:
        tensors = (index, input, count_num, dist_num, count_loc, shape_label, pass_count,
                   object_coords, shape_map, locations_class_min, locations_class_max,
                   numerosity_min_tensor, numerosity_max_tensor, n_real_glimpses)
        if resamples_active:
            # input (idx 1), shape_label (idx 5) and n_real_glimpses (idx 13) carry the resample
            # axis built above; everything else (counts, map targets, ...) is the same regardless
            # of which glimpses were taken, so stays indexed normally.
            dset = ResampledTensorDataset(tensors, resampled_indices={1, 5, 13}, deterministic=not is_train)
        else:
            dset = TensorDataset(*tensors)
        # dset = TensorDataset(input, count_num, dist_num, count_loc, shape_label, pass_count)
        # dset = TensorDataset(input, target, all_loc, shape_label, pass_count)
        # dset = TensorDataset(input, target, true_loc, None, shape_label, pass_count)
    bs = config.batch_size if batch_size is None else batch_size
    loader = DataLoader(dset, batch_size=bs, shuffle=True)
    loader.filename = dataset.filename.data
    loader.image_width = image_width
    loader.image_height = image_height
    dataset.close()
    
    return loader



# def get_loader(dataset, config, batch_size=None):
#     """Prepare a torch DataLoader for the provided dataset.

#     Other input arguments control what the input features should be and what
#     datatype the target should be, depending on what loss function will be used.
#     The outer argument appends the flattened outer product of the two input
#     vectors (xy and shape) to the input tensor. This is hypothesized to help
#     enable the network to rely on an integration of the two streams
#     """
#     train_on = config.train_on
#     cross_entropy_loss = config.cross_entropy
#     outer = config.outer
#     shape_format = config.shape_input
#     model_type = config.model_type
#     target_type = config.target_type
#     # Create shape and or xy tensors
#     dataset['shape1'] = dataset['shape']
#     shape_array = np.stack(dataset['shape'], axis=0)
#     if config.sort:
#         shape_arrayA = shape_array[:, :, 0] # Distractor
#         shape_array_rest = shape_array[:, :, 1:] # Everything else
#         shape_array_rest.sort(axis=-1) # ascending order
#         shape_array_rest = shape_array_rest[:, :, ::-1] # descending order
#         shape_array =  np.concatenate((np.expand_dims(shape_arrayA, axis=2), shape_array_rest), axis=2)
#     shape_label = torch.tensor(shape_array).float().to(config.device)
#     ### PIXEL/SHAPE INPUT ###
#     if train_on == 'both' or train_on =='shape':
#         def convert(symbolic):
#             """return array of 4 lists of nonsymbolic"""
#             # dataset size x n glimpses x n shapes (100 x 4 x 9)
#             # want to convert to 100 x 4 x n_shapes in this glimpse x 3)
#             coords = [(x,y) for (x,y) in product([0.2, 0.5, 0.8], [0.2, 0.5, 0.8])]
#             indexes = np.arange(9)
#             # [word for sentence in text for  word in sentence]
#             # nonsymbolic = [(glimpse[idx], coords[idx][0], coords[idx][1]) for glimpse in symbolic for idx in glimpse.nonzero()[0]]
#             nonsymbolic = [[],[],[],[]]
#             for i, glimpse in enumerate(symbolic):
#                 np.random.shuffle(indexes)
#                 nonsymbolic[i] = [(glimpse[idx], coords[idx][0], coords[idx][1]) for idx in indexes]
#             return nonsymbolic
#         if shape_format == 'parametric':
#             converted = dataset['shape1'].apply(convert)
#             shape_input = torch.tensor(converted).float().to(config.device)
#             # shape_label = torch.tensor(dataset['shape']).float().to(config.device)
#             # shape = [torch.tensor(glimpse).float().to(config.device) for glimpse in converted]
#         elif shape_format == 'tetris':
#             print('Tetris pixel inputs.')
#             # shape_label = torch.tensor(dataset['shape']).float().to(config.device)
#             shape_input = torch.tensor(dataset['tetris glimpse pixels']).float().to(config.device)
#         elif shape_format == 'solarized':
#             if 'cnn' in model_type:
#                 image_array = np.stack(dataset['solarized image'], axis=0)
#                 shape_input = torch.tensor(image_array).float().to(config.device)
#                 shape_input = torch.unsqueeze(shape_input, 1)  # 1 channel
#             elif model_type == 'recurrent_control':
#                 image_array = np.stack(dataset['solarized image'], axis=0)
#                 nex, w, h = image_array.shape
#                 image_array = image_array.reshape(nex, -1)
#                 shape_input = torch.tensor(image_array).float().to(config.device)
#             else:
#                 glimpse_array = np.stack(dataset['sol glimpse pixels'], axis=0)
#                 shape_input = torch.tensor(glimpse_array).float().to(config.device)

#         elif 'noise' in shape_format:
#             if ('cnn' in model_type and 'ventral' not in model_type) or 'whole' in model_type:
#                 image_array = np.stack(dataset['noised_image'], axis=0)
#                 shape_input = torch.tensor(image_array).float().to(config.device)
#                 shape_input = torch.unsqueeze(shape_input, 1)  # 1 channel
#             elif 'glimpsing' in model_type:
#                 image_array = np.stack(dataset['noised_image'], axis=0)
#                 shape_input = torch.tensor(image_array).float().to(config.device)
#                 shape_input = torch.unsqueeze(shape_input, 1)  # 1 channel
#                 salience = np.stack(dataset['saliency'], axis=0)
#                 # standardize
#                 salience /= salience.max()
#                 salience = torch.tensor(salience).float().to(config.device)
#             elif model_type == 'recurrent_control' or model_type == 'feedforward':
#                 image_array = np.stack(dataset['noised_image'], axis=0)
#                 nex, w, h = image_array.shape
#                 image_array = image_array.reshape(nex, -1)
#                 shape_input = torch.tensor(image_array).float().to(config.device)
#             else:
#                 if ('2channel' in shape_format):
#                     assert 'dist noi glimpse pixels' in dataset.columns
#                     tar_glimpse_array = np.stack(dataset['target noi glimpse pixels'], axis=0)
#                     dist_glimpse_array = np.stack(dataset['dist noi glimpse pixels'], axis=0)
#                     glimpse_array = np.concatenate((tar_glimpse_array, dist_glimpse_array), axis=-1)
#                 else:
#                     try:
#                         glimpse_array = np.stack(dataset['noi_glimpse_pixels'], axis=0)
#                     except:
#                         glimpse_array = np.stack(dataset['noi glimpse pixels'], axis=0)
#                 glimpse_array -= glimpse_array.min()
#                 glimpse_array /= glimpse_array.max()
#                 print(f'pixel range: {glimpse_array.min()}-{glimpse_array.max()}')
#                 # if 'cnn' in config.ventral:
#                 #     glimpse_array = glimpse_array.reshape(-1, config.n_glimpses, 6, 6)
#                 # we're going to reshape later instead

#                 shape_input = torch.tensor(glimpse_array).float().to(config.device)
#             # shape_label = torch.tensor(shape_array).float().to(config.device)
#         elif shape_format == 'pixel_std':
#             glimpse_array = np.stack(dataset['char glimpse pixels'], axis=0)
#             glimpse_array = np.std(glimpse_array, axis=-1) / 0.4992277987669841  # max std in training
#             shape_input = torch.tensor(glimpse_array).unsqueeze(-1).float().to(config.device)
#         elif shape_format == 'pixel_mn+std':
#             glimpse_array = np.stack(dataset['char glimpse pixels'], axis=0)
#             std = np.std(glimpse_array, axis=-1) / 0.4992277987669841  # max std in training
#             mn = np.mean(glimpse_array, axis=-1) #/ max mean is 1 in training set
#             glimpse_array = np.stack((mn, std), axis=-1)
#             shape_input = torch.tensor(glimpse_array).float().to(config.device)
#         elif shape_format == 'pixel_count':
#             glimpse_array = np.stack(dataset['char glimpse pixels'], axis=0)
#             n, s, _ = glimpse_array.shape
#             all_counts = np.zeros((n, s, 1))
#             for i, seq in enumerate(glimpse_array):
#                 for j, glimpse in enumerate(seq):
#                     unique, counts = np.unique(glimpse, return_counts=True)
#                     all_counts[i, j, 0] = counts.min()/36
#             # unique, counts = np.unique(glimpse_array[0], return_counts=True, axis=0)
#             shape_input = torch.tensor(all_counts).float().to(config.device)
#         elif 'symbolic' in shape_format: # symbolic shape input
#             # shape_array = np.stack(dataset['shape'], axis=0)
#             # shape_input = torch.tensor(dataset['shape']).float().to(config.device)
#             # shape_label = torch.tensor(shape_array).float().to(config.device)
#             if 'ghost' in shape_format:
#                 # remove distractor shape
#                 shape_array[:, :, 0] = 0
#             shape_input = torch.tensor(shape_array).float().to(config.device)
#     ### XY LOCATION INPUT ###
#     if train_on == 'both' or train_on == 'xy':
#         xy_array = np.stack(dataset['xy'], axis=0)
#         # xy_array = np.stack(dataset['glimpse coords'], axis=0)
#         # norm_xy_array = xy_array/20
#         # xy should now already be the original scaled xy between 0 and 1. No need to rescale (since alphabetic)
#         norm_xy_array = xy_array * 1.2
#         # norm_xy_array = xy_array / 21
#         # xy = torch.tensor(dataset['xy']).float().to(config.device)
#         xy = torch.tensor(norm_xy_array).float().to(config.device)

#     # Create merged input (or not)
#     if train_on == 'xy':
#         input = xy
#     elif train_on == 'shape':
#         input = shape_input
#     elif train_on == 'both' and 'glimpsing' not in model_type:
#         if outer:
#             assert shape_format != 'parametric'  # not implemented outer with nonsymbolic
#             # dataset['shape.t'] = dataset['shape'].apply(lambda x: np.transpose(x))
#             # kernel = np.outer(sh, xy) for sh, xy in zip
#             def get_outer(xy, shape):
#                 return [np.outer(x,s).flatten() for x, s in zip(xy, shape)]
#             dataset['kernel'] = dataset.apply(lambda x: get_outer(x.xy, x.shape1), axis=1)
#             kernel = torch.tensor(dataset['kernel']).float().to(config.device)
#             input = torch.cat((xy, shape_input, kernel), dim=-1)
#         else:
#             input = torch.cat((xy, shape_input), dim=-1)

#     ### NUMBER LABEL ###
#     if cross_entropy_loss:
#         # better to do this in the training code where we can get all as the sum of the two others
#         if target_type == 'all':
#             total_num = dataset['locations'].apply(sum)
#             target = torch.tensor(total_num).long().to(config.device)
#             count_num = target
#             if 'numerosity_dist' in dataset.columns:
#                 dist_num = torch.tensor(dataset['numerosity_dist']).long().to(config.device)
#             else:
#                 notA = dataset['locations_to_count'].apply(sum)
#                 dist_num = torch.tensor(count_num - notA).long().to(config.device)
#         elif 'unique' in config.challenge:
#             count_num = torch.tensor(dataset['num_unique']).long().to(config.device)
#             dist_num = torch.zeros_like(count_num).long().to(config.device)
#         else:
#             # target = torch.tensor(dataset['numerosity']).long().to(config.device)
#             if 'numerosity_dist' in dataset.columns:
#                 count_num = torch.tensor(dataset['numerosity_count']).long().to(config.device)
#                 dist_num = torch.tensor(dataset['numerosity_dist']).long().to(config.device)
#             else:
#                 count_num = torch.tensor(dataset['numerosity']).long().to(config.device)
#                 dist_num = torch.zeros_like(count_num).long().to(config.device)
#     else:
#         count_num = torch.tensor(dataset['numerosity']).float().to(config.device)
#     try:
#         pass_count = torch.tensor(dataset['pass_count']).float().to(config.device)
#     except:
#         pass_count = torch.tensor(dataset['pass count']).float().to(config.device)
    
#     ### MAP LABEL ###
#     # true_loc = torch.tensor(dataset['locations']).float().to(config.device)
#     if 'locations_count' in dataset.columns:
#         count_loc = torch.tensor(dataset['locations_count']).float().to(config.device)
#         dist_loc = torch.tensor(dataset['locations_distract']).float().to(config.device)
#         all_loc = torch.tensor(dataset['locations']).float().to(config.device)
#         true_loc = (all_loc, count_loc)
#     elif 'locations_to_count' in dataset.columns:
#         count_loc = torch.tensor(dataset['locations_to_count']).float().to(config.device)
#         all_loc = torch.tensor(dataset['locations']).float().to(config.device)
#     else:
#         all_loc = torch.tensor(dataset['locations']).float().to(config.device)
#         count_loc = all_loc
    
#     if target_type == 'all':
#         count_loc = all_loc

#     if shape_format == 'parametric':
#         dset = TensorDataset(xy, shape_input, target, all_loc, shape_label, pass_count)
#     if '2map' in model_type:
#         dset = TensorDataset(input, count_num, dist_num, count_loc, dist_loc, shape_label, pass_count)
#     elif 'ghost' in shape_format:
#         dset = TensorDataset(input, count_num, count_loc, shape_label, pass_count)
#     elif 'glimpsing' in model_type:
#         dset = TensorDataset(shape_input, salience, count_num, dist_num, count_loc, shape_label, pass_count)
#     else:
#         dset = TensorDataset(input, count_num, dist_num, count_loc, shape_label, pass_count)
#         # dset = TensorDataset(input, count_num, dist_num, count_loc, shape_label, pass_count)
#         # dset = TensorDataset(input, target, all_loc, shape_label, pass_count)
#         # dset = TensorDataset(input, target, true_loc, None, shape_label, pass_count)
#     bs = config.batch_size if batch_size is None else batch_size
#     loader = DataLoader(dset, batch_size=bs, shuffle=True)
#     return loader

def choose_loader(config):
    if getattr(config, 'curriculum', ''):
        trainset = get_curriculum_dataset(config, 'train')
        train_loader = get_loader(trainset, config, gaze='free')

        test_loaders = []
        for condition in ('ood_combo_inrange_n', 'ood_combo_ood_n', 'seen_combo_ood_n', 'seen_combo_inrange_n'):
            testset = get_curriculum_dataset(config, 'test', test_condition=condition)
            loader = get_loader(testset, config, batch_size=2500, gaze='free', is_train=False)
            loader.testset = condition
            loader.viewing = 'free'
            loader.shapes = config.shapestr
            loader.lums = config.luminances
            test_loaders.append(loader)

        return [train_loader, test_loaders]

    train_size = config.train_size
    test_size = config.test_size
    # try:
        # config.lum_sets = [[0.1, 0.5, 0.9], [0.2, 0.4, 0.6, 0.8]]
    config.lum_sets = [[0.1, 0.4, 0.7], [0.3, 0.6, 0.9]]
    lums1 = [0.1, 0.4, 0.7]
    lums2 = [0.3, 0.6, 0.9]
    lums12 = [0.1, 0.4, 0.7, 0.3, 0.6, 0.9]
    if config.human_sim:
        train_lums = lums2
        val_lums = lums2
        ood_lums = lums1
        trainset = get_dataset(train_size, config.shapestr, config, train_lums, solarize=config.solarize)
        validation_set = get_dataset(test_size, config.shapestr, config, val_lums, solarize=config.solarize)
        OODboth_set = get_dataset(test_size, config.testshapestr[-1], config, ood_lums, solarize=config.solarize)
        # test_xarray = {'validation': validation_set, "OODboth":OODboth_set}
        fixed_gaze = 'fixed no_covert' if 'no_covert' in config.shape_input else 'fixec'
        val_free = get_loader(validation_set, config, batch_size=2500, gaze='free')
        val_free.testset = 'validation'
        val_free.viewing = 'free'
        val_free.shapes = config.shapestr
        val_free.lums = [0.1, 0.4, 0.7]

        val_fixed = get_loader(validation_set, config, batch_size=2500, gaze=fixed_gaze)
        val_fixed.testset = 'validation'
        val_fixed.viewing = 'fixed'
        val_fixed.shapes = config.shapestr
        val_fixed.lums = [0.1, 0.4, 0.7]

        
        ood_free = get_loader(OODboth_set, config, batch_size=2500, gaze='free')
        ood_free.testset = 'ood'
        ood_free.viewing = 'free'
        ood_free.shapes = config.testshapestr[-1]
        ood_free.lums = config.lum_sets[-1]

        ood_fixed = get_loader(OODboth_set, config, batch_size=2500, gaze=fixed_gaze)
        ood_fixed.testset = 'ood'
        ood_fixed.viewing = 'fixed'
        ood_fixed.shapes = config.testshapestr[-1]
        ood_fixed.lums = config.lum_sets[-1]
    
        test_loaders = [val_free, val_fixed, ood_free, ood_fixed]
    elif config.mixed:
        train_lums = lums1

        trainset = get_dataset(train_size, config.shapestr, config, train_lums, solarize=config.solarize)
        diff1_config = deepcopy(config)
        diff1_config.mixed = False
        diff1_config.distinctive = 1
        diff1_testset = get_dataset(test_size, config.shapestr, diff1_config, train_lums, solarize=config.solarize)
        diff06_config = deepcopy(config)
        diff06_config.mixed = False
        diff06_config.distinctive = 0.6
        diff06_testset = get_dataset(test_size, config.shapestr, diff06_config, train_lums, solarize=config.solarize)
        diff03_config = deepcopy(config)
        diff03_config.mixed = False
        diff03_config.distinctive = 0.3
        diff03_testset = get_dataset(test_size, config.shapestr, diff03_config, train_lums, solarize=config.solarize)

        

        same_config = deepcopy(config)
        same_config.mixed = False
        same_config.same = True
        same_config.distinctive = 0
        same_testset = get_dataset(test_size, config.shapestr, same_config, train_lums, solarize=config.solarize)

        diff1_loader = get_loader(diff1_testset, diff1_config, batch_size=2500, gaze='free')
        diff1_loader.testset = 'Distinctive1'
        diff1_loader.viewing = 'free'
        diff1_loader.lums = config.lum_sets[-1]
        diff1_loader.shapes = config.testshapestr[-1]
        diff03_loader = get_loader(diff03_testset, diff03_config, batch_size=2500, gaze='free')
        diff03_loader.testset = 'Distinctive03'
        diff03_loader.viewing = 'free'
        diff03_loader.lums = config.lum_sets[-1]
        diff03_loader.shapes = config.testshapestr[-1]
        diff06_loader = get_loader(diff06_testset, diff06_config, batch_size=2500, gaze='free')
        diff06_loader.testset = 'Distinctive06'
        diff06_loader.viewing = 'free'
        diff06_loader.lums = config.lum_sets[-1]
        diff06_loader.shapes = config.testshapestr[-1]
        same_loader = get_loader(same_testset, same_config,batch_size=2500, gaze='free' )
        same_loader.testset = 'Same'
        same_loader.viewing = 'free'
        same_loader.lums = config.lum_sets[-1]
        same_loader.shapes = config.testshapestr[-1]
        test_loaders = [diff1_loader, diff06_loader, diff03_loader, same_loader]
    else: 
        train_lums = lums1
        val_lums = lums1
        ood_lums = lums2
        
        # Get xarrays
        trainset = get_dataset(train_size, config.shapestr, config, train_lums, solarize=config.solarize, pair_group='train')
        # testsets = [get_dataset(test_size, test_shapes, config, lums, solarize=config.solarize) for test_shapes, lums in product(config.testshapestr, config.lum_sets)]
        validation_set = get_dataset(test_size, config.shapestr, config, val_lums, solarize=config.solarize, pair_group='train')
        
        OODshape_set = get_dataset(test_size, config.testshapestr[-1], config, val_lums, solarize=config.solarize, pair_group='test')
        OODlum_set = get_dataset(test_size, config.shapestr, config, ood_lums, solarize=config.solarize, pair_group='train')
        OODboth_set = get_dataset(test_size, config.testshapestr[-1], config, ood_lums, solarize=config.solarize, pair_group='test')
        
        # test_xarray = {'validation': validation_set, 'OODshape': OODshape_set, 'OODlum':OODlum_set, "OODboth":OODboth_set}

         # Large batch size for test loader to test quicker
        val_free = get_loader(validation_set, config, batch_size=2500, gaze='free')
        val_free.testset = 'validation'
        val_free.viewing = 'free'
        val_free.shapes = config.shapestr
        val_free.pair_group = 'train'
        val_free.lums = [0.1, 0.4, 0.7]

        ood_shape_free = get_loader(OODshape_set, config, batch_size=2500, gaze='free')
        ood_shape_free.testset = 'ood_shape'
        ood_shape_free.viewing = 'free'
        ood_shape_free.shapes = config.testshapestr[-1]
        ood_shape_free.pair_group = 'test'
        ood_shape_free.lums = val_lums
        
        ood_lum_free = get_loader(OODlum_set, config, batch_size=2500, gaze='free')
        ood_lum_free.testset = 'ood_lum'
        ood_lum_free.viewing = 'free'
        ood_lum_free.shapes = config.shapestr
        ood_lum_free.pair_group = 'train'
        ood_lum_free.lums = config.lum_sets[-1]
        
        ood_both_free = get_loader(OODboth_set, config, batch_size=2500, gaze='free')
        ood_both_free.testset = 'ood_both'
        ood_both_free.viewing = 'free'
        ood_both_free.shapes = config.testshapestr[-1]
        ood_both_free.pair_group = 'test'
        ood_both_free.lums = config.lum_sets[-1]
        test_loaders = [val_free, ood_shape_free, ood_lum_free, ood_both_free]

    if 'mixed' in config.shape_input:
        if 'no_covert' in config.shape_input:
            traingaze = 'mixed no_covert'
        else:
            traingaze = 'mixed'
    else:
        traingaze = 'free'
    # traingaze = 'mixed' if 'mixed' in config.shape_input else 'free'
    train_loader = get_loader(trainset, config, gaze=traingaze)
    # except:
    #     config.lum_sets = [[0.0, 0.5, 1.0], [0.1, 0.3, 0.7, 0.9]]
    #     trainset = get_dataset(train_size, config.shapestr, config, [0.0, 0.5, 1.0], solarize=config.solarize)
    #     testsets = [get_dataset(test_size, test_shapes, config, lums, solarize=config.solarize) for test_shapes, lums in product(config.testshapestr, config.lum_sets)]
    
    # train_loader = get_loader(trainset, config.train_on, config.cross_entropy, config.outer, config.shape_input, model_type, target_type)
    # test_loaders = [get_loader(testset, config.train_on, config.cross_entropy, config.outer, config.shape_input, model_type, target_type) for testset in testsets]
 
   
    # test_loaders = [get_loader(testset, config, batch_size=2500) for testset in testsets]
    
    
    loaders = [train_loader, test_loaders]
    return loaders  #, test_xarray
