
import numpy as np
import torch
import glob
import cv2
import os
import os.path as osp

from ..lietorch import SE3
from .base import RGBDDataset

# cur_path = osp.dirname(osp.abspath(__file__))
# test_split = osp.join(cur_path, 'tartan_test.txt')
# test_split = open(test_split).read().split()


# test_split = [
#     "abandonedfactory/abandonedfactory/Easy/P011",
#     "abandonedfactory/abandonedfactory/Hard/P011",
#     "abandonedfactory_night/abandonedfactory_night/Easy/P013",
#     "abandonedfactory_night/abandonedfactory_night/Hard/P014",
#     "amusement/amusement/Easy/P008",
#     "amusement/amusement/Hard/P007",
#     "carwelding/carwelding/Easy/P007",
#     "endofworld/endofworld/Easy/P009",
#     "gascola/gascola/Easy/P008",
#     "gascola/gascola/Hard/P009",
#     "hospital/hospital/Easy/P036",
#     "hospital/hospital/Hard/P049",
#     "japanesealley/japanesealley/Easy/P007",
#     "japanesealley/japanesealley/Hard/P005",
#     "neighborhood/neighborhood/Easy/P021",
#     "neighborhood/neighborhood/Hard/P017",
#     "ocean/ocean/Easy/P013",
#     "ocean/ocean/Hard/P009",
#     "office2/office2/Easy/P011",
#     "office2/office2/Hard/P010",
#     "office/office/Hard/P007",
#     "oldtown/oldtown/Easy/P007",
#     "oldtown/oldtown/Hard/P008",
#     "seasidetown/seasidetown/Easy/P009",
#     "seasonsforest/seasonsforest/Easy/P011",
#     "seasonsforest/seasonsforest/Hard/P006",
#     "seasonsforest_winter/seasonsforest_winter/Easy/P009",
#     "seasonsforest_winter/seasonsforest_winter/Hard/P018",
#     "soulcity/soulcity/Easy/P012",
#     "soulcity/soulcity/Hard/P009",
#     "westerndesert/westerndesert/Easy/P013",
#     "westerndesert/westerndesert/Hard/P007",
    # 88f17505-9b19-437f-adb8-d193edd99685   0ded70f2-8256-f52f-d920-14a1167ae0ad 48fbe73f-05db-788e-60ce-73f7b479f12e
# ]

test_split = [ #
    # "ME000",
    "ME001",
    # "ME002",
    # "ME003",
    # "ME004",
    "ME005",
    # "ME006",
    # "ME007",
    "MH000",
    "MH001",
    # "MH002",
    "MH003",
    "MH004",
    # "MH005",
    # "MH006",
    # "MH007",
    # "abandonedfactory/abandonedfactory/P001" # 0.02431 0.04031 0.03785 0.04413 0.03071 0.0356
    # "abandonedfactory_night/abandonedfactory_night/P002"  # 0.05031  0.04936                          0.05809
    # "amusement/amusement/P008" #         0.07855
    # "carwelding/carwelding/P007" # 0.04735 0.06164                                    0.090266
    # "office2/office2/P003"  # 0.12705 0.14862
    # "soulcity/soulcity/P003" # 0.07000  0.05719
    # "seasidetown/seasidetown/P003"
    # "hospital/hospital/P000"
    # "japanesealley/japanesealley/P007"
    # "westerndesert/westerndesert/P002"
    # "neighborhood/neighborhood/P002"
    # "endofworld/endofworld/P001"
]

class TartanAir(RGBDDataset):

    # scale depths to balance rot & trans
    DEPTH_SCALE = 5.0

    def __init__(self, mode='training', **kwargs):
        self.mode = mode
        self.n_frames = 2
        self.edge_gt = kwargs.pop('edge_gt', False) # edge_gt
        super(TartanAir, self).__init__(name='TartanAir', **kwargs)  # edge_gt

    # @staticmethod 
    # def is_test_scene(scene):
    #     # print(scene, any(x in scene for x in test_split))
    #     return any(x in scene for x in test_split)
    
    @staticmethod 
    def is_test_scene(scene):
        test_scenes = [
            "abandonedfactory/abandonedfactory/P001",
            "abandonedfactory_night/abandonedfactory_night/P002",
            "amusement/amusement/P008",
            "carwelding/carwelding/P007",
            "office2/office2/P003",
            "soulcity/soulcity/P003"
        ]
        return scene in test_scenes

    def _build_dataset(self):
        from tqdm import tqdm
        print("Building TartanAir dataset")

        scene_info = {}
        scenes = glob.glob(osp.join(self.root, '*/*/*/*'))
        for scene in tqdm(sorted(scenes)):
            images = sorted(glob.glob(osp.join(scene, 'image_left/*.png')))
            depths = sorted(glob.glob(osp.join(scene, 'depth_left/*.npy')))
            edges = sorted(glob.glob(osp.join(scene, 'seg/*.png')))  # 

            if len(images) != len(depths) or len(images)!=len(edges):
                print(f":  {scene}  ({len(edges)})  ({len(images)}) ")
                continue

            for mask_file in edges:
                print(f"Loaded edges: {mask_file}")  # mask

            poses = np.loadtxt(osp.join(scene, 'pose_left.txt'), delimiter=' ')
            poses = poses[:, [1, 2, 0, 4, 5, 3, 6]]
            poses[:,:3] /= TartanAir.DEPTH_SCALE
            intrinsics = [TartanAir.calib_read()] * len(images)

            # graph of co-visible frames based on flow
            graph = self.build_frame_graph(poses, depths, intrinsics)

            scene = '/'.join(scene.split('/'))
            scene_info[scene] = {'images': images, 'depths': depths, 'edge': edges, 
                'poses': poses, 'intrinsics': intrinsics, 'graph': graph}

        return scene_info

    @staticmethod
    def calib_read():
        return np.array([320.0, 320.0, 320.0, 240.0])

    @staticmethod
    def image_read(image_file):
        return cv2.imread(image_file)

    @staticmethod
    def depth_read(depth_file):
        depth = np.load(depth_file) / TartanAir.DEPTH_SCALE
        depth[depth==np.nan] = 1.0
        depth[depth==np.inf] = 1.0
        return depth
    
    @staticmethod
    def edge_read(edge_file):
        """  """
        edge = cv2.imread(edge_file, cv2.IMREAD_GRAYSCALE)
        if edge is None:
            raise FileNotFoundError(f": {edge_file}")
        # 255
        edge[edge > 0] = 255
        return edge.astype(np.uint8)
    


