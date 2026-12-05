import copy
import unittest
import numpy as np
from interaction import InteractionSurvival

def node(identity,x):
    e=np.zeros(512);e[identity]=1
    return dict(cls='person',xy=(x,.5),bbox=(100,100,200,300),emb=e)

def replay(mode,order=False,edges=True):
    m=InteractionSurvival(mode)
    # Same focal person has short visits with partner 1 and long visits with
    # partner 2, with repeated calibration episodes and identical node count.
    for day,focal,partner,duration,offset in [(0,0,1,1200,0),(1,0,2,3600,0),(1,1,3,3600,7200),(2,0,1,1200,0)]:
        for t in range(0,duration+1,300):
            ns=[node(focal,.4),node(partner,.5)]
            if order:ns.reverse()
            m.step(day*86400+offset+t,str(day),ns,[(0,1)] if edges else [],True)
    ns=[node(0,.4),node(1,.5)]
    if order:ns.reverse()
    scores=[]
    for t in range(0,3601,300):
        ss,_=m.step(3*86400+t,'test',ns,[(0,1)] if edges else [],False)
        scores.append(max(ss))
    return m,np.array(scores)

class MechanismTests(unittest.TestCase):
    def test_specific_partner_changes_duration(self):
        _,s=replay('edge_age')
        _,n=replay('edge_age_node')
        self.assertGreater(s[-1],.9)
        self.assertLess(n[-1],.3)
        self.assertGreater(s[-1]-n[-1],.6)
        self.assertTrue(np.all(s[:6]==0.))
    def test_no_edges_means_no_graph_evidence(self):
        _,s=replay('edge_age_residual',edges=False)
        np.testing.assert_array_equal(s,np.zeros(len(s)))
    def test_permutation_invariance(self):
        _,a=replay('edge_age_residual')
        _,b=replay('edge_age_residual',order=True)
        np.testing.assert_allclose(a,b)
    def test_frozen_calibration_bank(self):
        m,_=replay('edge_age_residual')
        bank=copy.deepcopy(m.bank)
        for t in range(20):
            m.step(5*86400+t*300,'later',[node(0,.4),node(1,.5)],[(0,1)],False)
        self.assertEqual(len(bank),len(m.bank))
        for a,b in zip(bank,m.bank):
            self.assertEqual(a['duration'],b['duration'])
            np.testing.assert_array_equal(a['appearance'],b['appearance'])
    def test_future_frames_cannot_change_prefix(self):
        _,a=replay('edge_age_residual')
        m,b=replay('edge_age_residual')
        for t in range(20):m.step(9*86400+t*300,'future',[node(3,.7)],[],False)
        np.testing.assert_array_equal(a,b)
    def test_zero_residual_without_conditional_advantage(self):
        m,_=replay('edge_age_residual')
        for b in m.bank:b['edge_duration']=3600
        for t in range(0,6001,300):
            ss,_=m.step(10*86400+t,'equal',[node(0,.4),node(1,.5)],[(0,1)],False)
            self.assertEqual(max(ss),0.)

if __name__=='__main__':unittest.main()
