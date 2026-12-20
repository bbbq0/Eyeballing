"""Geometry and sampling tests independent of the clip."""
import unittest
import numpy as np
import cv2
from eyepov.perspective import eye_to_plane, plane_to_eye
from eyepov.project import Projector


class Mirror(unittest.TestCase):
    def test_sphere_round_trip(self):
        xyz=np.random.default_rng(22).uniform(-2.,2.,(64,64,2))
        for offset in [(0.,-.21),(.04,-.13),(0.,0.)]:
            back=eye_to_plane(plane_to_eye(xyz,offset),offset)
            np.testing.assert_allclose(back,xyz,atol=1e-6)

    def test_perspective_map(self):
        for mirrored in [True,False]:
            p=Projector(130,120,mirrored,shape="rect",reach=1.4,projection="rectilinear")
            maps=p._maps(2,130,80.,(0.,-.21))
            a,b=cv2.convertMaps(*maps[:2],cv2.CV_32FC1)
            xy=(np.stack([a,b],-1)+.5-260)/160
            plane=eye_to_plane(xy,(0.,-.21))
            target=np.array([[0,0],[p.w-1,p.h-1],[p.w//2,p.h//2],[48,76]])
            q=(target+.5-[p.w/2,p.h/2])*np.tan(np.deg2rad(65))/(p.w/2)
            q[:,0]*=1 if mirrored else -1
            np.testing.assert_allclose(plane[target[:,1],target[:,0]],q,atol=.004)

    def test_invalid_field(self):
        with self.assertRaises(ValueError):
            Projector(200,140,projection="rectilinear")
