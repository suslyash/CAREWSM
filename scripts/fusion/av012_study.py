"""Generate, run, validate, and freeze the AV-012 fusion matrix."""
from __future__ import annotations
import argparse, csv, json, statistics, subprocess
from pathlib import Path
import yaml
from collect_results import checkpoint, sha256, write_csv
ROOT=Path(__file__).resolve().parents[2]
CONFIGS=ROOT/'configs/fusion/av012'; RUNTIME=ROOT/'logs/fusion/av012'; REPORTS=ROOT/'reports/av012'
SOURCES={'audio':'audio_id2','video':'video_4','text':'text_id10'}
WEIGHTS=[(1.759119861030689,2.358878504672897),(1.747422680412371,2.375234521575985),(1.748143917761279,2.3653308480894686),(1.739749430523918,2.4134980988593155),(1.740846681922197,2.3594771241830066)]

def _anchor(run, root=None):
    dirs=sorted((root or (ROOT/'logs/fusion/advanced')).glob(run+'_*/'))
    if len(dirs)!=1: raise FileNotFoundError(f'{run}: {dirs}')
    selected,_,_,error=checkpoint(dirs[0])
    if error or selected is None: raise RuntimeError(f'{run}: {error}')
    return selected

def anchors(fold):
    return {'A':_anchor(f'unimodal__A2__fold{fold}'),'AT':_anchor(f'token_attention__A2_T10__fold{fold}'),'AV':_anchor(f'av__e4__fold{fold}', ROOT/'logs/fusion/av011')}

def config(arch,kind,loss,fold,run):
    avt=kind=='AVT'; modalities=['audio','video']+(['text'] if avt else []); a=anchors(fold)
    base=a['AV'] if avt else a['A']
    params={'architecture':arch,'modalities':modalities,'dimensions':{'audio':64,'video':128,'text':64},'base_checkpoint':str(base),'base_modalities':['audio','video'] if avt else ['audio'],'base_dimensions':{'audio':64,'video':128} if avt else {'audio':64},'base_model':'av011_e4' if avt else 'concat','av_base_checkpoint':str(a['A'])}
    if arch=='m3' and avt:
        params.update({'audio_text_checkpoint':str(a['AT']),'audio_text_model':'token_attention','audio_text_modalities':['audio','text'],'av_checkpoint':str(a['AV'])})
    pw=WEIGHTS[fold]
    loss_cfg={'name':'carewsm_masked_bce'} if loss=='l0' else {'name':'carewsm_weighted_depression_parkinson_bce','params':{'depression_pos_weight':pw[0],'parkinson_pos_weight':pw[1]}}
    return {'data':{'name':'carewsm_fusion','params':{'care_root':'/media/maxim/Databases/CARE','wsm_root':'/media/maxim/Databases/WSM_NEW','manifest':'reports/feature_audit/sample_feature_availability.csv','validity_manifest':'logs/fusion/advanced/audit/availability.csv','fold':fold,'modalities':modalities,'audio_source':'audio_id2','video_source':'video_4','text_source':'text_id10','representation_key':'shared_features','extra_representation_keys':{'video':['depression_features','pd_features']},'common_cohort':True,'strict_test_split':True,'batch_size':32,'num_workers':8,'shuffle_train':True}},'model':{'name':'carewsm_av012_fusion','params':params},'loss':loss_cfg,'metrics':[{'name':'carewsm_masked_multitask_classification'}],'optimizer':{'name':'adamw_optimizer','params':{'lr':1e-4,'weight_decay':0.0}},'seed':5,'train':{'params':{'collect_cache':True,'device':'cuda','epochs':50,'grad_clip_norm':1.0,'log_every_steps':100,'mixed_precision':True}},'experiment_info':{'params':{'experiment_name':'fusion/av012','run_name':run,'include_time':False}},'callbacks':[{'name':'carewsm_validation_monitor','params':{}},{'name':'checkpoint_callback','params':{'filename_template':'epoch={epoch}_{monitor}={value:.4f}.pt','log_path':'logs','experiment_name':'fusion/av012','run_name':run,'mode':'max','monitor':'val_mean_corpora_tasks/macro_recall','save_last':True,'save_top_k':1}},{'name':'early_stopping_callback','params':{'min_delta':0.0,'mode':'max','monitor':'val_mean_corpora_tasks/macro_recall','patience':7}},{'name':'carewsm_summary_callback','params':{'filename':'summary.txt'}}],'logging':[]}

def generate():
    CONFIGS.mkdir(parents=True,exist_ok=True); rows=[]
    for kind in ('AV','AVT'):
      for arch in ('m1','m2','m3'):
       for loss in ('l0','l1'):
        for fold in range(5):
         run=f'{kind.lower()}__{arch}__{loss}__fold{fold}'; path=CONFIGS/f'{run}.yaml'; path.write_text(yaml.safe_dump(config(arch,kind,loss,fold,run),sort_keys=False)); rows.append({'run_name':run,'kind':kind,'architecture':arch,'loss':loss,'fold':fold,'config':str(path.relative_to(ROOT)),'config_sha256':sha256(path)})
    write_csv(CONFIGS/'manifest.csv',rows,list(rows[0])); print(f'Generated {len(rows)} AV-012 configurations')

def rows(): return list(csv.DictReader((CONFIGS/'manifest.csv').open()))
def check():
    rs=rows()
    if len(rs)!=60: raise ValueError(f'expected 60 configs, got {len(rs)}')
    for row in rs:
      path=ROOT/row['config']; cfg=yaml.safe_load(path.read_text())
      if sha256(path)!=row['config_sha256']: raise ValueError(row['run_name'])
      if not cfg['data']['params']['strict_test_split']: raise ValueError(row['run_name'])
      for key in ('base_checkpoint','audio_text_checkpoint','av_checkpoint'):
       value=cfg['model']['params'].get(key)
       if value and not Path(value).is_file(): raise FileNotFoundError(value)
    print('60 AV-012 configurations and frozen anchors validated')
def trained(run):
    dirs=sorted(p for p in RUNTIME.glob(run+'_*') if p.is_dir())
    if not dirs: raise FileNotFoundError(f'{run}: no runtime directory')
    selected,epoch,_,error=checkpoint(dirs[-1])
    if error or selected is None: raise RuntimeError(error)
    return selected,epoch
def evaluate(path,ckpt,split):
    import chimera_plugin, torch
    from chimera_ml.core.config import ExperimentConfig
    from chimera_ml.training.builders import BuildContext,build_datamodule,build_loss,build_metrics,build_model,build_train_config
    from chimera_ml.training.trainer import Trainer
    from chimera_ml.utils.seed import define_seed
    chimera_plugin.register(); cfg=ExperimentConfig.from_yaml(str(path)); define_seed(5); context=BuildContext(config=cfg,stage='eval'); data=build_datamodule(cfg.section('data'),context=context); model=build_model(cfg.section('model'),context=context)
    if ckpt: model.load_state_dict(torch.load(ckpt,map_location='cpu',weights_only=True)['model_state_dict'])
    trainer=Trainer(model=model,loss_fn=build_loss(cfg.section('loss'),context=context),optimizer=None,metrics=build_metrics(cfg.get('metrics'),context=context),config=build_train_config(cfg.section('train')),callbacks=[])
    values=trainer.evaluate(data.val_dataloader() if split=='val' else data.test_dataloader()); return {k:float(v) for k,v in values.items() if k.startswith((split+'_',))}
def run(filters):
    for row in rows():
      if any(filters.get(k) and row[k] not in filters[k] for k in ('kind','architecture','loss','fold')): continue
      out=RUNTIME/'results'/f"{row['run_name']}.json"
      if out.exists(): continue
      path=ROOT/row['config']; RUNTIME.mkdir(parents=True,exist_ok=True); subprocess.run([str(ROOT/'.venv/bin/chimera-ml'),'train','-c',str(path)],check=True); ckpt,epoch=trained(row['run_name']); metrics=evaluate(path,ckpt,'val'); out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps({'row':row,'checkpoint':str(ckpt),'checkpoint_sha256':sha256(ckpt),'selected_epoch':epoch,'metrics':metrics},indent=2)+'\n')
def validate():
    results=[]
    for row in rows():
      payload=json.loads((RUNTIME/'results'/f"{row['run_name']}.json").read_text()); m=payload['metrics']; comps=[m[f'{n}/macro_recall'] for n in ('val_care/depression','val_care/parkinson','val_wsm/depression','val_wsm/parkinson')]; results.append({**row,'overall_val_uar':sum(comps)/4,'checkpoint':payload['checkpoint'],'checkpoint_sha256':payload['checkpoint_sha256'],'selected_epoch':payload['selected_epoch']})
    REPORTS.mkdir(parents=True,exist_ok=True); write_csv(REPORTS/'validation_results.csv',results,list(results[0])); summaries=[]
    for kind in ('AV','AVT'):
      for arch in ('m1','m2','m3'):
       for loss in ('l0','l1'):
        group=[r for r in results if r['kind']==kind and r['architecture']==arch and r['loss']==loss]; vals=[float(r['overall_val_uar']) for r in group]; s={'kind':kind,'architecture':arch,'loss':loss,'overall_val_uar_mean':statistics.mean(vals),'overall_val_uar_sd':statistics.stdev(vals)}
        for c in ('val_care/depression','val_care/parkinson','val_wsm/depression','val_wsm/parkinson'): s[c.replace('/','_')]=statistics.mean(float(json.loads((RUNTIME/'results'/f"{r['run_name']}.json").read_text())['metrics'][c+'/macro_recall']) for r in group)
        summaries.append(s)
    write_csv(REPORTS/'validation_summary.csv',summaries,list(summaries[0])); winners={}
    for kind in ('AV','AVT'):
      cand=[s for s in summaries if s['kind']==kind]; w=max(cand,key=lambda s:float(s['overall_val_uar_mean'])); winners[kind]={'kind':kind,**w,'folds':[r for r in results if r['kind']==kind and r['architecture']==w['architecture'] and r['loss']==w['loss']]}
    (REPORTS/'selected_winners.json').write_text(json.dumps({'selection':'validation_only','winners':winners},indent=2)+'\n'); print('Validation winners fixed')
def final_test():
    winners=json.loads((REPORTS/'selected_winners.json').read_text())['winners']; output={}
    for kind,w in winners.items():
      folds=[]
      for f in w['folds']:
       path=ROOT/f['config']; ckpt=Path(f['checkpoint']); folds.append(evaluate(path,ckpt,'test'))
      agg={}
      for key in folds[0]: agg[key+'_mean']=statistics.mean(x[key] for x in folds); agg[key+'_sd']=statistics.stdev(x[key] for x in folds)
      comps=[agg[f'test_{n}/macro_recall_mean'] for n in ('care/depression','care/parkinson','wsm/depression','wsm/parkinson')]; overall=statistics.mean(comps)
      output[kind]={'configuration':w,'overall_test_uar':overall,'overall_test_uar_sd':statistics.stdev([statistics.mean([f[f'test_{n}/macro_recall'] for n in ('care/depression','care/parkinson','wsm/depression','wsm/parkinson')]) for f in folds]),'target':0.8041 if kind=='AV' else 0.82,'target_reached':overall>(0.8041 if kind=='AV' else 0.82),'metrics':agg}
    (REPORTS/'final_test.json').write_text(json.dumps(output,indent=2)+'\n'); print(json.dumps(output,indent=2))
def main():
 p=argparse.ArgumentParser(); p.add_argument('action',choices=['generate','check','run','validate','final-test']); p.add_argument('--kinds',nargs='+'); p.add_argument('--architectures',nargs='+'); p.add_argument('--losses',nargs='+'); p.add_argument('--folds',nargs='+'); a=p.parse_args()
 if a.action=='generate': generate()
 elif a.action=='check': check()
 elif a.action=='run': run({'kind':set(a.kinds or []),'architecture':set(a.architectures or []),'loss':set(a.losses or []),'fold':set(a.folds or [])})
 elif a.action=='validate': validate()
 else: final_test()
if __name__=='__main__': main()
