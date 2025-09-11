import numpy as np
import pickle
import os
import tqdm

from torch.utils.data import Dataset

from feeders import tools
"""
COCO_JOINT: {0: "nose", 1: "left_eye", 2: "right_eye", 3: "left_ear", \
    4: "right_ear", 5: "left_shoulder", 6: "right_shoulder", 7: "left_elbow", \
    8: "right_elbow", 9: "left_wrist", 10: "right_wrist", 11: "left_hip", \
    12: "right_hip", 13: "left_knee", 14: "right_knee", 15: "left_ankle", \
    16: "right_ankle"}
"""
EPSILON = 1.e-7
FLIP_KEYPOINT_INDICES = {"COCO_JOINT": [0, 2, 1, 4, 3, 6, 4, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
}

def import_class(name):
    components = name.split('.')
    mod = __import__(components[0])
    for comp in components[1:]:
        mod = getattr(mod, comp)
    return mod


class Feeder(Dataset):
    def __init__(self, data_path, label_path=None, p_interval=1, split='train', random_choose=False, random_shift=False,
                 random_move=False, random_rot=False, window_size=-1, normalization=False, debug=False, use_mmap=False,
                 bone=False, vel=False, protocol=None):
        """
        Feeder for pkl files (ntu120_3danno.pkl format)
        :param data_path: path to pkl file
        :param label_path: not used for pkl files
        :param split: training set or test set
        :param random_choose: If true, randomly choose a portion of the input sequence
        :param random_shift: If true, randomly pad zeros at the begining or end of sequence
        :param random_move:
        :param random_rot: rotate skeleton around xyz axis
        :param window_size: The length of the output sequence
        :param normalization: If true, normalize input sequence
        :param debug: If true, only use the first 100 samples
        :param use_mmap: If true, use mmap mode to load data, which can save the running memory
        :param bone: use bone modality or not
        :param vel: use motion modality or not
        :param only_label: only load label for ensemble score compute
        """

        self.debug = debug
        self.data_path = data_path
        self.label_path = label_path
        self.split = split
        self.random_choose = random_choose
        self.random_shift = random_shift
        self.random_move = random_move
        self.window_size = window_size
        self.normalization = normalization
        self.use_mmap = use_mmap
        self.p_interval = p_interval
        self.random_rot = random_rot
        self.bone = bone
        self.vel = vel
        self.protocol = protocol  # 'xsub' or 'xset' or None
        self.max_frame_length = 300
        self.sk_num = 2
        self.crop_frame = False  # if false, use uniform sampling instead of cropping when T > max_frame_length
        # augmentation flags / helpers (not implemented yet – keep False to avoid attribute errors)
        self.augment = False
        self.input_dims = 4  # (x,y,score(optional), maybe z) after channel-first moveaxis
        self.load_data()
        if normalization:
            self.get_mean_map()

    def load_data(self):
        """Load PKL data supporting two formats:
        1) Simple NTU format with keys: train_data, train_label, test_data, test_label.
        2) COCO-style dict with 'annotations' each containing keypoint arrays (M,T,V,C) & keypoint_score.
        """
        with open(self.data_path, 'rb') as f:
            data_dict = pickle.load(f)
        
        # --- Case 2: COCO-style annotations ---
        if isinstance(data_dict, dict) and 'annotations' in data_dict:
            annotations = data_dict['annotations']
            
            # If protocol specified and split separation exists, filter by protocol-specific splits
            if self.protocol is not None and 'split' in data_dict:
                # Get splits from the 'split' key
                splits = data_dict['split']
                split_train_key = f'{self.protocol}_train'
                split_val_key = f'{self.protocol}_val'
                train_ids = set(splits.get(split_train_key, []))
                val_ids = set(splits.get(split_val_key, []))
            else:
                train_ids, val_ids = None, None

            target_ids = None
            if self.split == 'train' and train_ids is not None:
                target_ids = train_ids
            elif self.split == 'test' and val_ids is not None:
                target_ids = val_ids

            skeleton_list = []
            labels = []
            video_ids = []
            for ann in annotations:
                vid = ann.get('frame_dir') or ann.get('video_id') or ann.get('vid')
                if target_ids is not None and vid not in target_ids:
                    continue
                kps = ann['keypoint']          # (M,T,V,C)
                kps_score = ann.get('keypoint_score')  # (M,T,V)
                if kps_score is None:
                    # create dummy score of ones
                    kps_score = np.ones(kps.shape[:-1], dtype=np.float32)
                # Normalize & pad spatial coords (assume xy in 0..W/H)
                img_shape = ann.get('img_shape', None)
                if img_shape is not None:
                    h, w = img_shape[0], img_shape[1]
                    kps = self.norm_pad(kps, w, h)
                # Append score as extra channel -> (M,T,V,4)
                data_mtvc = np.concatenate([kps, kps_score[..., np.newaxis]], axis=-1)
                M, T, V, Cc = data_mtvc.shape
                # Temporal handling: crop or uniform sample if too long
                if T > self.max_frame_length:
                    if self.crop_frame:
                        data_mtvc = data_mtvc[:, :self.max_frame_length]
                    else:
                        step = T / self.max_frame_length
                        idxs = (np.arange(self.max_frame_length) * step).astype(int)
                        data_mtvc = data_mtvc[:, idxs]
                    T = data_mtvc.shape[1]
                # Pad temporal dimension to max_frame_length
                if T < self.max_frame_length:
                    pad_shape = (M, self.max_frame_length - T, V, Cc)
                    data_mtvc = np.concatenate([data_mtvc, np.zeros(pad_shape, dtype=data_mtvc.dtype)], axis=1)
                # Keep top sk_num persons by total score
                if M > self.sk_num:
                    person_scores = kps_score.sum(axis=(1,2))  # (M,)
                    keep_idx = np.argsort(-person_scores)[:self.sk_num]
                    data_mtvc = data_mtvc[keep_idx]
                elif M < self.sk_num:
                    pad_m = self.sk_num - M
                    data_mtvc = np.concatenate([data_mtvc, np.zeros((pad_m, self.max_frame_length, V, Cc), dtype=data_mtvc.dtype)], axis=0)
                # Reorder to (T, M, V, C)
                sample = np.transpose(data_mtvc, (1,0,2,3))
                skeleton_list.append(sample.astype(np.float32))
                labels.append(ann['label'])
                video_ids.append(vid)

            self.skeleton_data = skeleton_list
            self.label = np.array(labels, dtype=np.int64)
            self.video_id = video_ids
            self.sample_name = [f'{self.split}_{i}' for i in range(len(self.skeleton_data))]
            # Early exit if no samples (avoid further shape munging)
            if len(self.skeleton_data) == 0:
                print(f"WARNING: No samples loaded for {self.split} with protocol {self.protocol}")
                return

            # Build a unified numpy array for mean/std computation if needed later
            # Shape: (N, T, M, V, C)
            arr = np.stack(self.skeleton_data, axis=0)
            # Convert to (N, C, T, V, M)
            self.data = np.moveaxis(arr, -1, 2).transpose(0, 4, 1, 3, 2)

        # # --- Case 1: Simple NTU format fallback ---
        # expected_keys = {'train_data', 'train_label', 'test_data', 'test_label'}
        # data_dict = data_dict["split"][]
        # if isinstance(data_dict, dict) and expected_keys.issubset(set(data_dict.keys())):
        #     if self.split == 'train':
        #         self.data = data_dict['train_data']
        #         self.label = np.array(data_dict['train_label'], dtype=np.int64)
        #         self.sample_name = [f'train_{i}' for i in range(len(self.data))]
        #     elif self.split == 'test':
        #         self.data = data_dict['test_data']
        #         self.label = np.array(data_dict['test_label'], dtype=np.int64)
        #         self.sample_name = [f'test_{i}' for i in range(len(self.data))]
        #     else:
        #         raise NotImplementedError('data split only supports train/test')

        #     # Adapt shapes -> want (N,C,T,V,M)
        #     if self.data.ndim == 4:  # (N,T,V,C)
        #         N, T, V, Cc = self.data.shape
        #         self.data = self.data.reshape(N, T, V, Cc, 1).transpose(0, 3, 1, 2, 4)
        #     elif self.data.ndim == 5:  # (N,T,V,C,M)
        #         self.data = self.data.transpose(0, 3, 1, 2, 4)
        #     else:
        #         raise ValueError(f'Unexpected data shape {self.data.shape}')
        #     # Provide skeleton_data view for consistency with __getitem__ logic (reverse of above)
        #     arr = self.data.transpose(0, 2, 4, 3, 1)  # (N,T,M,V,C)
        #     self.skeleton_data = [np.transpose(a, (0,2,1,3)) for a in arr]  # store as (T,M,V,C) each
        #     self.video_id = self.sample_name
        #     return

        # raise ValueError('Unrecognized PKL format: unable to parse data.')

    def norm_pad(self, keypoints, img_width, img_height):
        # Normalize coordinates while keeping the aspect ratio.
        if img_width > img_height:
            keypoints[..., 0] =  keypoints[..., 0] / img_width
            keypoints[..., 1] = (keypoints[..., 1] + (img_width - img_height) / 2.0) / img_width
        else:
            keypoints[..., 0] = (keypoints[..., 0] + (img_height - img_width) / 2.0) / img_height
            keypoints[..., 1] =  keypoints[..., 1] / img_height
        return keypoints

    def get_mean_map(self):
        data = self.data
        N, C, T, V, M = data.shape
        self.mean_map = data.mean(axis=2, keepdims=True).mean(axis=4, keepdims=True).mean(axis=0)
        self.std_map = data.transpose((0, 2, 4, 1, 3)).reshape((N * T * M, C * V)).std(axis=0).reshape((C, 1, V, 1))

    def __len__(self):
        return int(len(self.label)) if hasattr(self, 'label') else 0

    def __iter__(self):
        return self

    # def __getitem__(self, index):
    #     data_numpy = self.data[index]
    #     label = self.label[index]
    #     data_numpy = np.array(data_numpy)
    #     valid_frame_num = np.sum(data_numpy.sum(0).sum(-1).sum(-1) != 0)
    #     # reshape Tx(MVC) to CTVM
    #     data_numpy = tools.valid_crop_resize(data_numpy, valid_frame_num, self.p_interval, self.window_size)
    #     if self.random_rot:
    #         data_numpy = tools.random_rot(data_numpy)
    #     if self.bone:
    #         from .bone_pairs import ntu_pairs
    #         bone_data_numpy = np.zeros_like(data_numpy)
    #         for v1, v2 in ntu_pairs:
    #             bone_data_numpy[:, :, v1 - 1] = data_numpy[:, :, v1 - 1] - data_numpy[:, :, v2 - 1]
    #         data_numpy = bone_data_numpy
    #     if self.vel:
    #         data_numpy[:, :-1] = data_numpy[:, 1:] - data_numpy[:, :-1]
    #         data_numpy[:, -1] = 0

    #     return data_numpy, label, index

    def __getitem__(self, index):
        if len(self.skeleton_data) == 0:
            raise IndexError('Empty dataset: no skeleton samples loaded.')
        video_id = self.video_id[index]
        skeleton_data = np.array(self.skeleton_data[index], copy=True)  # (T,M,V,C)
        label = int(self.label[index])

        # Basic masking: if score channel (last) is zero -> zero coords
        if skeleton_data.shape[-1] >= 3:
            score_mask = (skeleton_data[..., -1] == 0.0)
            skeleton_data[score_mask, 0:2] = 0.0

        # Convert to (C,T,V,M)
        # Current shape (T,M,V,C) -> move C front then transpose persons last
        input_data = np.moveaxis(skeleton_data, -1, 0)  # (C,T,M,V)
        input_data = input_data.transpose(0,1,3,2)  # (C,T,V,M)

        return input_data, label, video_id


    def top_k(self, score, top_k):
        rank = score.argsort()
        hit_top_k = [l in rank[i, -top_k:] for i, l in enumerate(self.label)]
        return sum(hit_top_k) * 1.0 / len(hit_top_k)
