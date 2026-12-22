from unittest import TestCase
from experiments.physical_set.jumpers import score
from experiments.physical_set.score import components
from labguardian.electrical import compile_nets,score_graphs
from labguardian.physical import WINDOW,grid_nodes,node_map,validate_grid

class TestPhysicalSet(TestCase):
    def test_scope(self):
        self.assertEqual(len(grid_nodes(WINDOW)),460)
        self.assertEqual(len(grid_nodes()),830)
        with self.assertRaises(ValueError):grid_nodes('arbitrary')
        with self.assertRaises(ValueError):validate_grid([],100,100,WINDOW)

    def test_pair_matching(self):
        ref=[[[0,0],[50,10]],[[0,50],[50,60]]]
        rev=ref[0][::-1]
        self.assertEqual(score([rev,rev],ref,37),dict(tp=1,fp=1,fn=1))
        self.assertEqual(score([[[0,0],[69,10]]],ref,37)['tp'],0)
        self.assertEqual(score([],ref,37)['fn'],2)

    def test_supply_wire(self):
        from experiments.physical_set.score import signatures
        a,b=components('B07'),components('B08')
        net=lambda x:compile_nets(x,node_map(),set())
        self.assertEqual(score_graphs(net(a),net(b))['connection_f1'],1)
        self.assertNotEqual(signatures(a),signatures(b))
