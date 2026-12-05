"""Matched interventions; parameter counts and all substitutions are explicit."""
import math
import torch
from stgn.encoders import PopulationEncoder,_bernoulli
from stgn.memory import LIFMemoryCell

class ContinuousCell(LIFMemoryCell):
    def forward(self,x,v=None):
        if v is None:v=torch.zeros(self.dim)
        previous=torch.zeros(self.dim);outputs=[]
        for t in range(x.shape[-1]):
            v=self.leak*v+self.w_in(x[:,t])+self.w_rec(previous)
            activity=torch.sigmoid(v-self.v_th)
            v=v*(1-activity);outputs.append(activity);previous=activity
        if self.stateful:v=self.frame_decay*v
        return torch.stack(outputs,dim=-1),v

class NumericEncoder(PopulationEncoder):
    """Raw coordinates/circular sin-cos, repeated to preserve dimensionality.
    Bernoulli sampling retained in raw_spiking; removed in raw_continuous.
    Fixed projection of appearance is shared with the population encoder.
    """
    def __init__(self,cfg,continuous=False):
        super().__init__(cfg);self.continuous=continuous
    def spread(self,values,n):
        x=torch.as_tensor(values,dtype=torch.float32)
        return x.repeat((n+len(x)-1)//len(x))[:n].clamp(0,1)
    def signal(self,r):
        return r[:,None].expand(-1,self.cfg.t_steps) if self.continuous else _bernoulli(r,self.cfg.t_steps,self.gen)
    def encode_time(self,ts):
        c=self.cfg;sec=ts.hour*3600+ts.minute*60+ts.second+ts.microsecond/1e6
        r={}
        for key,angle,n in [('hour',2*math.pi*sec/86400,c.k_hour),('dow',2*math.pi*ts.weekday()/7,c.k_dow),('dom',2*math.pi*(ts.day-1)/31,c.k_dom)]:
            r[key]=self.spread([(math.sin(angle)+1)/2,(math.cos(angle)+1)/2],n)
        return r,{k:self.signal(v) for k,v in r.items()}
    def encode_node(self,embedding,xy,velocity,time_rates,time_spikes):
        c=self.cfg;loc=self.spread(xy,c.k_loc)
        motion=self.spread([.5+.5*velocity[0]/c.v_max,.5+.5*velocity[1]/c.v_max],c.k_motion)
        identity=torch.sigmoid(8*(self.rank.proj@(embedding/(embedding.norm()+1e-8))))
        x=torch.cat([self.signal(identity),self.signal(loc),time_spikes['hour'],time_spikes['dow'],time_spikes['dom'],self.signal(motion)])
        return x,dict(loc=loc,motion=motion,**time_rates)

class RatePopulationEncoder(PopulationEncoder):
    def encode_time(self,ts):
        rates=self.time.rates(ts)
        return rates,{k:v[:,None].expand(-1,self.cfg.t_steps) for k,v in rates.items()}
    def encode_node(self,embedding,xy,velocity,time_rates,time_spikes):
        loc=self.place.rates(xy);motion=self.motion.rates(velocity)
        # Preserve rank-order identity information as continuous ranked amplitudes.
        rank_spikes=self.rank(embedding)
        times=rank_spikes.argmax(dim=1).float()
        identity=1-times/max(self.cfg.t_steps-1,1)
        signals=[identity,loc,time_rates['hour'],time_rates['dow'],time_rates['dom'],motion]
        return torch.cat(signals)[:,None].expand(-1,self.cfg.t_steps),dict(loc=loc,motion=motion,**time_rates)

def configure(model,arm):
    cfg=model.cfg
    if arm in ('continuous_dynamics','continuous_population','raw_continuous'):
        for parent,key in [(model,'lif'),(model.gat,'lif')]:
            old=getattr(parent,key);new=ContinuousCell(old.dim,cfg,old.stateful);new.load_state_dict(old.state_dict());setattr(parent,key,new)
    if arm=='continuous_population':model.encoder=RatePopulationEncoder(cfg)
    if arm in ('raw_spiking','raw_continuous'):model.encoder=NumericEncoder(cfg,arm=='raw_continuous')
    model.disable_neural_graph=arm=='no_neural_graph'
