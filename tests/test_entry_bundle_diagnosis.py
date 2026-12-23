"""Complementary route proof, pruning, and real reservation/dwell controls."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from covor.explore.completion_opportunity import CompletionOpportunity
from scripts.explore.diagnose_entry_bundles import audit_unions, schedule_witness


class BundleDiagnosisTests(unittest.TestCase):
    def model(self):
        class Graph:
            xyz = np.zeros((4,3),int)
            node_known = np.array([True, False, False, True])
            def _raw_neighbors(self, u):
                return [(v, 1., []) for v in {0:[1], 1:[0,2], 2:[1,3], 3:[2]}[u]]
        m = CompletionOpportunity.__new__(CompletionOpportunity)
        m.g=Graph(); m.indices={1:np.array([0]),2:np.array([1])}
        m.components=np.array([0,-1,-1,1]); m.root={0}; m.targets={'goal':[3]}
        return m

    def test_complementary_pair_opens_serial_route_without_singleton_reward(self):
        result=audit_unions(self.model(), np.array([[.5,0.],[0.,.8]]))
        self.assertEqual(result['counts']['1']['positive'],0)
        self.assertEqual(result['counts']['2']['complementary'],1)
        self.assertEqual(result['positive_bundles'][0]['targets'],{'goal':.5})

    def test_duplicate_observation_cannot_supply_missing_serial_proof(self):
        result=audit_unions(self.model(), np.array([[.5,0.],[.5,0.],[.5,0.]]))
        self.assertTrue(result['pruned_by_all_view_upper'])
        self.assertEqual(result['ideal_body_upper'],{'goal':1.})
        self.assertEqual(result['counts']['3']['positive'],0)

    def test_three_separate_gaps_need_all_three_views(self):
        class Graph:
            xyz=np.zeros((5,3),int)
            node_known=np.array([True,False,False,False,True])
            def _raw_neighbors(self,u):
                return [(v,1.,[]) for v in (u-1,u+1) if 0<=v<5]
        model=CompletionOpportunity.__new__(CompletionOpportunity)
        model.g=Graph();model.indices={1:np.array([0]),2:np.array([1]),3:np.array([2])}
        model.components=np.array([0,-1,-1,-1,1]);model.root={0};model.targets={'goal':[4]}
        result=audit_unions(model,np.eye(3)*.5)
        self.assertEqual(result['counts']['2']['positive'],0)
        self.assertEqual(result['counts']['3']['complementary'],1)
        self.assertEqual(result['positive_bundles'][0]['targets'],{'goal':.5})

    def test_pending_task_and_capture_dwell_count_against_deadline(self):
        flight=SimpleNamespace(avoid=lambda _:SimpleNamespace(route=lambda a,b:np.array([a,b])))
        motion=dict(vmax=1.,amax=1.5,yaw_rate=1.,pitch_rate=1.,max_wait=0.,
                    reservation_dt=.1,radius=.14,margin=.04)
        cfg=dict(motion=motion,capture_dwell=6.)
        states=[dict(id=0,p=np.zeros(3),traj=None,task_until=190.,active=True,
                     failed=False,yaw=0.,pitch=0.)]
        pool=[dict(id='c0',position=[1.,0.,0.],yaw=0.,pitch=0.)]
        self.assertFalse(schedule_witness([0],pool,states,flight,cfg,180.,12.)['found'])
        result=schedule_witness([0],pool,states,flight,cfg,180.,32.)
        self.assertTrue(result['found'])
        self.assertEqual(result['visits'][0]['departure'],190.)
        self.assertGreater(result['finish'],196.)


if __name__ == '__main__':
    unittest.main()
