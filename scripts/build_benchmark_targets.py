"""Freeze benchmark jobs and target identities; no RouseAtlas training is launched."""
import csv,hashlib,json
from pathlib import Path
from collections import Counter
root=Path.cwd();release=root/'data/ROUSEATLAS_V45';out=root/'results/benchmark_protocol';out.mkdir(parents=True,exist_ok=True)
views=[('task1',1,'s01_task1_task2/manifest_40pct.csv'),('task2',2,'s01_task1_task2/manifest_40pct.csv'),('task3_alphaflex',3,'task3_alphaflex/manifest_40pct_static.csv'),('tier1_allatom',1,'manifest_tier1_allatom.csv')]
jobs=[];targets=[]
for view,task,name in views:
 path=release/name;digest=hashlib.sha256(path.read_bytes()).hexdigest()
 rows=[r for r in csv.DictReader(path.open()) if r['split']=='test']
 for strict in (False,True):
  selected=[r for r in rows if not strict or str(r['lt30_to_train']).lower() in {'true','1'}];scope='lt30' if strict else 'lt40'
  for r in selected:
   targets.append(dict(view=view,task=task,scope=scope,manifest=name,manifest_sha256=digest,record_id=r['record_id'],group=r['group'],path=str((path.parent/r['path']).relative_to(release)),length=int(r['length']),starling_supported=int(r['length'])<=380))
  for method in ('gaussian_chain','flory_saw','obs_bootstrap','composition_prior'):
   jobs.append(dict(id=f'{view}_{method}_{scope}',kind='polymer',method=method,view=view,task=task,scope=scope,manifest=name,manifest_sha256=digest,targets=len(selected),status='pending_phase0'))
  if task!=2:
   for method in ('STARLING','IDPFold2','BioEmu_optional'):
    jobs.append(dict(id=f'{view}_{method}_{scope}',kind='external_ensemble',method=method,view=view,task=task,scope=scope,manifest=name,manifest_sha256=digest,targets=len(selected),status='pending_phase0'))
for probe,task in [('albatross','albatross'),('disprot_pu','joint_protected_v1')]:
 name=f'task4_probes/{probe}/manifest_40pct.csv';path=release/name
 for method in ('biophysics','plm'):
  for scope in ('lt40','lt30'):
   jobs.append(dict(id=f'{probe}_{method}_{scope}',kind='probe',method=method,view=probe,task=task,scope=scope,manifest=name,manifest_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),status='pending_phase0'))
(out/'jobs.json').write_text(json.dumps(jobs,indent=2))
with (out/'targets.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=targets[0].keys());w.writeheader();w.writerows(targets)
counts=Counter((r['view'],r['scope']) for r in targets)
summary={'status':'targets_frozen_scores_incomplete','manifest_hashes':{v[2]:hashlib.sha256((release/v[2]).read_bytes()).hexdigest() for v in views},'counts':{f'{k[0]}_{k[1]}':v for k,v in counts.items()},'tier1_actual_task':1,'tier1_reason':'NPZ contains region_id=0 only; task3 would reject it','wetlab_scope':'independent reserved holdout; lt30-to-current-train not supplied','starling_max_supported_length':380,'oracle_target_selection':'pending; deterministic shared representative targets must be frozen before any designs','required_models':['STARLING','IDPFold2','ProteinMPNN','ESM-IF1'],'optional_models':['BioEmu'],'ablation_cells':45}
(out/'scope.json').write_text(json.dumps(summary,indent=2))
# Existing completed scores remain historical and cannot satisfy phase1 gate alone.
lines=['# 外部 Benchmark 靶子表（待完成）','','当前阶段0尚未完成，本文件不是已完成榜单；未运行项无分数，不允许据此启动阶段2。','','|赛道|口径|测试条目|STARLING长度支持条目|','|---|---|---:|---:|']
for (view,scope),count in counts.items():
 n=sum(r['view']==view and r['scope']==scope and r['starling_supported'] for r in targets)
 lines.append(f'|{view}|{scope}|{count}|{n}|')
lines+=['','Tier-1 原始 NPZ 无折叠域标签，按正向全原子赛道评分（task=1），不能标作结构域条件 Task 3。','','STARLING 官方上限380 aa，超范围报告不支持及覆盖率；禁止静默裁剪后当作完整链评分。','','湿实验为独立预留靶子；当前封版没有与 `<30%` 训练集距离对应的标记，需另外核定才能宣称双口径。','','复本物理下界见 benchmark_protocol/replicate_noise_baseline.json。逆向设计靶子列表尚待冻结，所有模型必须共用同一列表。','','原有物理基线分数位于 baselines/，阶段0结束后复核后复用，Tier-1与全部外部模型仍未完成。']
(root/'results/01_benchmark_leaderboard.md').write_text('\n'.join(lines)+'\n')
(out/'replicate_noise_baseline.json').write_bytes((release/'replicates_100/replicate_noise_baseline.json').read_bytes())
print(json.dumps(summary,indent=2))
