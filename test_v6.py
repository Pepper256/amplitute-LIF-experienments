"""CPU regression tests: synthetic tensors only, no dataset or real training."""
import argparse
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import torch
from torch.utils.data import DataLoader, TensorDataset
from v5_neuron import spike, surrogate_grad, step
from model import NeuronCfg, SpikingMLP
from ann_activation import ActMLP, make_act
from bench import timing
import train

torch.set_num_threads(1)

class V6Tests(unittest.TestCase):
    def test_linear_affine_same_gradient(self):
        v = torch.tensor([-2., -.1, 0., .1, 2.], dtype=torch.float64) + 1
        for gm in ('full','branch','gate','sig'):
            a, b = v.clone().requires_grad_(), v.clone().requires_grad_()
            y = spike(a, f_shape='linear', amp_cap=float('inf'), grad_mode=gm)
            z = spike(b, f_shape='affine', f_const=1., grad_mode=gm)
            torch.testing.assert_close(y,z)
            torch.testing.assert_close(torch.autograd.grad(y.sum(),a)[0], torch.autograd.grad(z.sum(),b)[0])
    def test_legacy_and_cap_ste(self):
        v = torch.tensor([-1., 3.], requires_grad=True)
        new = spike(v, amp_cap=1.)
        old = spike(v, amp_cap=1., jump_rule='legacy')
        ste = spike(v, amp_cap=1., cap_grad='ste')
        torch.testing.assert_close(new, old); torch.testing.assert_close(new, ste)
        d = surrogate_grad(v.detach()-1,25.,'fast_sigmoid')
        torch.testing.assert_close(torch.autograd.grad(new.sum(),v)[0],d)
        torch.testing.assert_close(torch.autograd.grad(old.sum(),v)[0],d*torch.tensor([-1.,2.]))
        torch.testing.assert_close(torch.autograd.grad(ste.sum(),v)[0],d+torch.tensor([0.,1.]))
    def test_branch_finite_difference(self):
        for shape in ('linear','sigmoid','tanh','tanh_const','atan_const','affine','square','square_const','sigmoid_bias'):
            v=torch.tensor([-.3, .9, 1.1, 1.8, 2.2],dtype=torch.float64,requires_grad=True)
            f=lambda x:spike(x,f_shape=shape,grad_mode='branch',amp_cap=1.)
            g=torch.autograd.grad(f(v).sum(),v)[0]
            num=(f(v.detach()+1e-6)-f(v.detach()-1e-6))/2e-6
            torch.testing.assert_close(g,num,atol=1e-7,rtol=1e-6)
    def test_reset_and_ann_equivalence(self):
        v=torch.tensor([.5,2.],requires_grad=True)
        for reset,want in [('zero',[.5,0.]),('subtract',[.5,1.])]:
            _,_,r=step(v,1.,1.,25.,'fast_sigmoid','full',False,reset)
            torch.testing.assert_close(r,torch.tensor(want))
        for shape,act in [('sigmoid','hsig_full'),('tanh_const','hhtanh_full')]:
            snn=SpikingMLP(hidden=8,in_dim=4,T=1,cfg=NeuronCfg(f_shape=shape),input_scale=2.)
            ann=ActMLP(4,8,make_act(act),act_out=make_act(act),threshold=1.,input_scale=2.)
            ann.load_state_dict(snn.state_dict())
            # Force some exact threshold cases as well as firing and silent ones.
            with torch.no_grad():
                snn.fc1.bias[:3]=torch.tensor([1.,2.,0.]); snn.fc1.weight[:3].zero_(); snn.fc2.bias.fill_(1.)
                ann.load_state_dict(snn.state_dict())
            x=torch.rand(5,4)
            a,b=snn(x),ann(x)
            torch.testing.assert_close(a,b)
            a.sum().backward();b.sum().backward()
            for p,q in zip(snn.parameters(),ann.parameters()):torch.testing.assert_close(p.grad,q.grad)
    def test_cache_and_stats_path(self):
        for neuron in ('v5','v5_sub','v5_drive','v5_wsum','lif'):
            for readout in ('charge','count'):
                a=SpikingMLP(hidden=8,in_dim=4,T=4,cfg=NeuronCfg(neuron=neuron,f_shape='sigmoid'),readout=readout)
                b=copy.deepcopy(a);b.cache_direct=False
                x=torch.rand(5,4)
                y=a(x); z,st=b(x,return_stats=True)
                torch.testing.assert_close(y,z)
                y.sum().backward();z.sum().backward()
                for p,q in zip(a.parameters(),b.parameters()): torch.testing.assert_close(p.grad,q.grad,atol=1e-6,rtol=1e-5)
    def test_event_stats(self):
        net=SpikingMLP(hidden=2,in_dim=1,T=1,cfg=NeuronCfg(f_shape='tanh_const'))
        with torch.no_grad():net.fc1.weight.zero_();net.fc1.bias.fill_(1.)
        _,st=net(torch.zeros(1,1),return_stats=True)
        self.assertEqual(st['mean_spike_value'],.5);self.assertEqual(st['mean_amplitude'],0.)
        net.cfg=NeuronCfg(f_shape='tanh')
        _,st=net(torch.zeros(1,1),return_stats=True)
        self.assertEqual(st['hidden_events_per_sample'],0.);self.assertEqual(st['hidden_gate_count_per_sample'],2.)
    def test_evaluation_invalid_and_weighted(self):
        class Fake(torch.nn.Module):
            readout='charge';cfg=NeuronCfg(f_shape='sigmoid')
            def forward(self,x,return_both=False):
                return torch.full((len(x),2),float('nan')),torch.full((len(x),2),float('nan')),{}
        ld=DataLoader(TensorDataset(torch.zeros(3,1),torch.zeros(3,dtype=torch.long)),batch_size=2)
        d=train.evaluate(Fake(),ld,torch.device('cpu'))
        self.assertEqual(d['acc'],0.);self.assertEqual(d['nonfinite_samples'],1.)
        class Weighted(Fake):
            def forward(self,x,return_both=False):
                e=float(x.mean()); v=torch.ones(len(x),2)
                return v,v,{'hidden_events_per_sample':e,'hidden_charge_per_sample':e*e,'mean_spike_value':e,'mean_amplitude':e-.5}
        ld=DataLoader(TensorDataset(torch.tensor([[1.],[1.],[4.]]),torch.zeros(3,dtype=torch.long)),batch_size=2)
        d=train.evaluate(Weighted(),ld,torch.device('cpu'))
        self.assertAlmostEqual(d['mean_spike_value'],3.)
    def test_invalid_and_norm(self):
        v=torch.tensor([-1e30, float('inf'),float('nan')])
        y=spike(v,f_shape='square')
        self.assertEqual(float(y[0]),0.);self.assertTrue(torch.isnan(y[1:]).all())
        net=SpikingMLP(spike_norm='max');x=torch.zeros(1,4,requires_grad=True)
        net._drive_input(x).sum().backward();torch.testing.assert_close(x.grad,torch.ones_like(x))
        net=torch.nn.Linear(2,1);opt=torch.optim.Adam(net.parameters());before=copy.deepcopy(net.state_dict())
        with self.assertRaises(FloatingPointError):train.checked_step(net(torch.ones(1,2)).sum()*float('nan'),net,opt)
        for k,p in net.state_dict().items():torch.testing.assert_close(p,before[k])
    def test_timing_inference(self):
        def f():self.assertFalse(torch.is_grad_enabled());self.assertTrue(torch.is_inference_mode_enabled())
        timing(f,torch.device('cpu'),2,1)
    def test_train_pipeline_synthetic(self):
        # One tiny optimizer smoke test on artificial tensors, not a dataset experiment.
        x=torch.rand(8,1,28,28);y=torch.arange(8)%10
        ld=DataLoader(TensorDataset(x,y),batch_size=4)
        with tempfile.TemporaryDirectory() as tmp:
            args=['train.py','--device','cpu','--hidden','8','--T','2','--epochs','1','--f-shape','sigmoid','--out-dir',tmp]
            with patch('sys.argv',args),patch('train.get_loaders',return_value={k:ld for k in ('train','val','test')}):
                self.assertEqual(train.main(),0)
            d=json.loads((Path(tmp)/'summary.json').read_text())
            self.assertEqual(d['schema_version'],6);self.assertEqual(d['test_metrics']['nonfinite_samples'],0.)
            self.assertTrue((Path(tmp)/'best.pt').is_file())

if __name__=='__main__':unittest.main(verbosity=2)
