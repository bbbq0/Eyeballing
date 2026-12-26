"""Consistency checks for the experimental binocular gaze model."""
import unittest
import numpy as np
from eyepov.gaze import estimate,reflection_pixel,panel_pixel,closest
from eyepov.perspective import R_CORNEA,R_LIMBUS,plane_to_eye

class TestGaze(unittest.TestCase):
    def test_oblique_eye(self):
        f=2800.
        pp=np.array([1079.5,1919.5])
        C=np.array([36.,-11.,-217.])
        g=np.array([-.21,.35,np.sqrt(1-.21**2-.35**2)])
        L=C+np.sqrt(R_CORNEA**2-R_LIMBUS**2)*g
        proj=lambda p:pp+f*p[:2]/(-p[2])
        u,v,w=estimate(proj(L),f*R_LIMBUS/-L[2],proj(C),f,pp,-1,0.,0.)
        np.testing.assert_allclose(u,C,atol=1.e-9)
        np.testing.assert_allclose(v,g,atol=1.e-9)
        np.testing.assert_allclose(w,g,atol=1.e-9)
        np.testing.assert_allclose(reflection_pixel(C,-C,f,pp),proj(C),atol=1.e-7)
        pixel=reflection_pixel(C,w,f,pp)
        d=np.r_[(pixel-pp)/f,-1.];d/=np.linalg.norm(d)
        point=d*(d@C-np.sqrt((d@C)**2-C@C+R_CORNEA**2))
        normal=(point-C)/R_CORNEA
        np.testing.assert_allclose(d-2.*(d@normal)*normal,w,atol=1e-6)
    def test_mapping_preserves_mirroring(self):
        plane=np.array([.25,-.3])
        off=[0.,-.21]
        src=plane_to_eye(plane,off)*83+[7,9]
        out=panel_pixel(src,[7,9],83,off)
        np.testing.assert_allclose(out,[464.5,309.5]+plane*[-1.,1.]*465/np.tan(np.deg2rad(65.)))
    def test_gaze_convergence(self):
        A=np.array([-31.,0.,-204.]);B=A+[62.,0.,0.]
        Z=np.array([15.,48.,10.])
        a,b=closest(A,Z-A,B,Z-B)
        np.testing.assert_allclose([a,b],[Z,Z],atol=1.e-8)
        for va,vb in [([0.,0.,1.],[0.,0.,1.]),([-1.,0.,1.],[1.,0.,1.])]:
            self.assertTrue(np.isnan(closest(A,va,B,vb)).all())
    def test_unsupported_case(self):
        c,v,_=estimate([0,0],80,[1000,800],2800,[0,0],1)
        self.assertTrue(np.isnan(c).all() and np.isnan(v).all())
        with self.assertRaises(ValueError):estimate([0,0],0,[0,0],2800,[0,0],1)
    def test_undefined_directions_preserve_valid_rows(self):
        # Resolving a missing ray to the principal point would falsely
        # suggest that the observer was looking directly into the camera.
        directions = [[0, 0, 0], [0, 0, -1], [0, 0, 1]]
        with np.errstate(all="raise"):
            pixels = reflection_pixel([0, 0, -200], directions, 500, [100, 200])
        self.assertTrue(np.isnan(pixels[:2]).all())
        np.testing.assert_allclose(pixels[2], [100, 200])

    def test_invalid_scale_and_projection_inputs(self):
        for radius in (0., -2., np.inf, np.nan):
            with self.assertRaises(ValueError):
                estimate([0, 0], radius, [0, 0], 500, [0, 0], 1)
            with self.assertRaises(ValueError):
                panel_pixel([1, 1], [0, 0], radius, [0, 0])
        with self.assertRaises(ValueError):
            panel_pixel([1, 1], [0, 0], 24, [0, 0], fov=180.)
        with self.assertRaises(ValueError):
            reflection_pixel([0, 0, -200], [0, 0, 1], -1, [0, 0])

    def test_identical_iris_different_gaze(self):
        args=([103,74],82,[101,57],2800,[104,81])
        c1,g1,v1=estimate(*args,1,0.)
        c2,g2,v2=estimate(*args,1,5.)
        np.testing.assert_allclose(c1,c2)
        np.testing.assert_allclose(g1,g2)
        self.assertAlmostEqual(np.rad2deg(np.arccos(v1@v2)),5.)
