from __future__ import annotations
import argparse,csv,json,statistics,subprocess
from pathlib import Path
import yaml
from collect_results import checkpoint,sha256,write_csv
ROOT=Path(__file__).resolve().parents[2]; CFG=ROOT/'configs/fusion/logit_m2'; RUN=ROOT/'logs/fusion/logit_m2'; REP=ROOT/'reports/av012/logit_m2'
W=[(1.759119861,2.358878504),(1.747422680,2.375234522),(1.748143918,2.365330849),(1.739749430,2.413498098),(1.740846681,2.359477124)]
def make(kind,fold):
 mods=['audio','video']+(['text'] if kind=='AVT' else []); run=f'{kind.lower()}__m2_logits__fold{fold}'; a,p=W[fold]
 return {'data':{'name':'carewsm_fusion','params':{'care_root':'/media/maxim/Databases/CARE','wsm_root':'/media/maxim/Databases/WSM_NEW','manifest':'reports/feature_audit/sample_feature_availability.csv','validity_manifest':'logs/fusion/advanced/audit/availability.csv','fold':fold,'modalities':mods,'audio_source':'audio_id2','video_source':'video_4','text_source':'text_id10','representation_key':'shared_features','extra_logit_modalities':mods,'common_cohort':True,'strict_test_split':True,'batch_size':32,'num_workers':8,'shuffle_train':True}},'model':{'name':'carewsm_logit_cross_attention','params':{'modalities':mods}},'loss':{'name':'carewsm_weighted_depression_parkinson_bce','params':{'depression_pos_weight':a,'parkinson_pos_weight':p}},'metrics':[{'name':'carewsm_masked_multitask_classification'}],'optimizer':{'name':'adamw_optimizer','params':{'lr':1e-4,'weight_decay':0}},'seed':5,'train':{'params':{'collect_cache':True,'device':'cuda','epochs':50,'grad_clip_norm':1.0,'log_every_steps':100,'mixed_precision':True}},'experiment_info':{'params':{'experiment_name':'fusion/logit_m2','run_name':run,'include_time':False}},'callbacks':[{'name':'carewsm_validation_monitor','params':{}},{'name':'checkpoint_callback','params':{'filename_template':'epoch={epoch}_{monitor}={value:.4f}.pt','log_path':'logs','experiment_name':'fusion/logit_m2','run_name':run,'mode':'max','monitor':'val_mean_corpora_tasks/macro_recall','save_last':True,'save_top_k':1}},{'name':'early_stopping_callback','params':{'min_delta':0,'mode':'max','monitor':'val_mean_corpora_tasks/macro_recall','patience':7}},{'name':'carewsm_summary_callback','params':{'filename':'summary.txt'}}],'logging':[]}
def generate():
 CFG.mkdir(parents=True,exist_ok=True); rows=[]
 for kind in ('AV','AVT'):
  for fold in range(5):
   run=f'{kind.lower()}__m2_logits__fold{fold}'; p=CFG/f'{run}.yaml'; p.write_text(yaml.safe_dump(make(kind,fold),sort_keys=False)); rows.append({'run_name':run,'kind':kind,'fold':fold,'config':str(p.relative_to(ROOT)),'config_sha256':sha256(p)})
 write_csv(CFG/'manifest.csv',rows,list(rows[0])); print('generated 10')
def rows(): return list(csv.DictReader((CFG/'manifest.csv').open()))
def trained(run):
 ds=sorted(RUN.glob(run+'_*')); selected,epoch,_,err=checkpoint(ds[-1]);
 if err or selected is None: raise RuntimeError(err)
 return selected,epoch
def evaluate(p,ckpt,split):
 import chimera_plugin,torch
 from chimera_ml.core.config import ExperimentConfig
 from chimera_ml.training.builders import BuildContext,build_datamodule,build_loss,build_metrics,build_model,build_train_config
 from chimera_ml.training.trainer import Trainer
 from chimera_ml.utils.seed import define_seed
 chimera_plugin.register(); c=ExperimentConfig.from_yaml(str(p)); define_seed(5); ctx=BuildContext(config=c,stage='eval'); d=build_datamodule(c.section('data'),context=ctx); m=build_model(c.section('model'),context=ctx); m.load_state_dict(torch.load(ckpt,map_location='cpu',weights_only=True)['model_state_dict']); t=Trainer(model=m,loss_fn=build_loss(c.section('loss'),context=ctx),optimizer=None,metrics=build_metrics(c.get('metrics'),context=ctx),config=build_train_config(c.section('train')),callbacks=[]); vals=t.evaluate(d.val_dataloader() if split=='val' else d.test_dataloader()); return {k:float(v) for k,v in vals.items() if k.startswith(split+'_')}
def run(kind=None):
 for row in rows():
  if kind and row['kind'] != kind:
   continue
  out=RUN/'results'/f"{row['run_name']}.json"
  if out.exists(): continue
  RUN.mkdir(parents=True,exist_ok=True); p=ROOT/row['config']; subprocess.run([str(ROOT/'.venv/bin/chimera-ml'),'train','-c',str(p)],check=True); ck,e=trained(row['run_name']); out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps({'row':row,'checkpoint':str(ck),'checkpoint_sha256':sha256(ck),'selected_epoch':e,'metrics':evaluate(p,ck,'val')},indent=2))
def validate():
 rs=[]
 for row in rows():
  if row['kind'] != 'AV':
   continue
  q=json.loads((RUN/'results'/f"{row['run_name']}.json").read_text()); m=q['metrics']; c=[m[f'{n}/macro_recall'] for n in ('val_care/depression','val_care/parkinson','val_wsm/depression','val_wsm/parkinson')]; rs.append({**row,'overall_val_uar':sum(c)/4,'checkpoint':q['checkpoint'],'checkpoint_sha256':q['checkpoint_sha256'],'selected_epoch':q['selected_epoch']})
 REP.mkdir(parents=True,exist_ok=True); write_csv(REP/'validation_results.csv',rs,list(rs[0])); s=[]
 g=rs; v=[r['overall_val_uar'] for r in g]; s.append({'kind':'AV','overall_val_uar_mean':statistics.mean(v),'overall_val_uar_sd':statistics.stdev(v)})
 write_csv(REP/'validation_summary.csv',s,list(s[0])); (REP/'selected_winners.json').write_text(json.dumps({'selection':'validation_only','winners':{'AV':{**s[0],'folds':rs}}},indent=2)); print(s)
def final_test():
 w=json.loads((REP/'selected_winners.json').read_text())['winners']; out={}
 for k,v in w.items():
  fs=[evaluate(ROOT/r['config'],Path(r['checkpoint']),'test') for r in v['folds']]; a={key+'_mean':statistics.mean(x[key] for x in fs) for key in fs[0]}; comps=[a[f'test_{n}/macro_recall_mean'] for n in ('care/depression','care/parkinson','wsm/depression','wsm/parkinson')]; out[k]={'overall_test_uar':statistics.mean(comps),'overall_test_uar_sd':statistics.stdev([statistics.mean([x[f'test_{n}/macro_recall'] for n in ('care/depression','care/parkinson','wsm/depression','wsm/parkinson')]) for x in fs]),'metrics':a,'configuration':v}
 (REP/'final_test.json').write_text(json.dumps(out,indent=2)); print(out)
if __name__=='__main__':
 p=argparse.ArgumentParser(); p.add_argument('action',choices=['generate','run','validate','final-test']); p.add_argument('--kind'); a=p.parse_args(); {'generate':generate,'run':lambda:run(a.kind),'validate':validate,'final-test':final_test}[a.action]()
