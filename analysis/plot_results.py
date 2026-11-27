"""New numerical reconstructions of paper plots, from exported CSV only."""
import argparse,csv,hashlib,json,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--data-root',type=Path,default=Path(__file__).resolve().parents[1]/'data')
 p.add_argument('--output-dir',type=Path,required=True)
 args=p.parse_args();root=args.data_root.resolve();out=args.output_dir.resolve()
 if out.exists() or out==root or root in out.parents:raise ValueError('Choose a new output directory outside input data')
 out.mkdir(parents=True);used={}
 def read(name):
  f=root/(name+'.csv');used[f.name]=hashlib.sha256(f.read_bytes()).hexdigest()
  with f.open(encoding='utf-8-sig') as stream:return list(csv.DictReader(stream))
 plt.rcParams.update({'font.family':'Arial','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','axes.labelsize':10,'legend.fontsize':8})
 def save(fig,name):
  fig.canvas.draw()
  fig.savefig(out/(name+'.pdf'),facecolor='white')
  fig.savefig(out/(name+'.svg'),facecolor='white')
  fig.savefig(out/(name+'.png'),dpi=600,facecolor='white')
  plt.close(fig)
 colors=['#0072B2','#777777','#E69F00','#CC79A7','#009E73','#D55E00']
 rows=read('cumulative_rewards');methods=list(dict.fromkeys(r['method'] for r in rows if 'all-LLM' not in r['method']))
 fig,ax=plt.subplots(figsize=(7.1,4.5));fig.subplots_adjust(left=.12,right=.97,bottom=.14,top=.76)
 for color,method in zip(colors,methods):
  rs=[r for r in rows if r['method']==method];x=np.array([int(r['step']) for r in rs]);y=np.array([float(r['mean']) for r in rs]);sd=np.array([float(r['sample_sd']) for r in rs])
  ax.plot(x,y,color=color,lw=1.5,label=method+' (n='+rs[0]['n']+')');ax.fill_between(x,y-sd,y+sd,color=color,alpha=.10,lw=0)
 ax.set(xlabel='Completed environment transitions',ylabel='Cumulative team reward',xlim=(0,500));ax.axhline(0,color='.8',lw=.5);ax.legend(loc='lower center',bbox_to_anchor=(.5,1.04),ncol=2,frameon=False)
 save(fig,'dynamic_performance')
 rows=read('action_distribution');methods=list(dict.fromkeys(r['method'] for r in rows));actions=sorted({r['action'] for r in rows});matrix=np.array([[sum(float(r['mean_percentage']) for r in rows if r['method']==m and r['action']==a) for a in actions] for m in methods])
 fig,ax=plt.subplots(figsize=(7.1,5.5));fig.subplots_adjust(left=.30,right=.96,bottom=.33,top=.94)
 im=ax.imshow(matrix,vmin=0,vmax=70,cmap='Blues',aspect='auto')
 ax.set_xticks(range(len(actions)));ax.set_xticklabels(actions,rotation=60,rotation_mode='anchor',ha='right',fontsize=8);ax.set_yticks(range(len(methods)));ax.set_yticklabels(methods,fontsize=8)
 for i in range(len(methods)):
  for j in range(len(actions)):
   ax.text(j,i,format(matrix[i,j],'.1f'),ha='center',va='center',fontsize=7,color='white' if matrix[i,j]>38 else 'black')
 ax.set_title('Mean episode share of new action submissions (%)',fontsize=10,pad=10)
 save(fig,'action_distribution')
 rows=read('repair_funnel');labels={'audited':'Original proposals audited','generation_attempted':'Generation attempted','second_audit_recorded':'Second review recorded','second_audit_approved':'Second review approved','applied_alternative':'Alternative applied','applied_fallback':'Fallback applied'}
 # Nested counts describe different gates, not independent samples; no error bars.
 fig,ax=plt.subplots(figsize=(7.1,3.5));fig.subplots_adjust(left=.34,right=.92,bottom=.17,top=.94)
 y=np.arange(len(rows));vals=[int(r['count']) for r in rows];ax.barh(y,vals,color='#0072B2');ax.set_yticks(y);ax.set_yticklabels([labels[r['stage']] for r in rows]);ax.invert_yaxis();ax.set(xlabel='Recorded decision count',xlim=(0,max(vals)*1.13))
 for i,v in enumerate(vals):ax.text(v+max(vals)*.015,i,str(v),va='center',fontsize=9)
 save(fig,'repair_verification')
 rows=read('offline_consistency');byep=read('offline_by_episode')
 fig,ax=plt.subplots(figsize=(7.1,3.7));fig.subplots_adjust(left=.11,right=.97,bottom=.28,top=.88)
 labels=['Action','Control','Disposition','Strict'];vals=[int(r['matches']) for r in rows];ax.bar(range(4),vals,color=['#0072B2','#0072B2','#009E73','#009E73'],width=.6)
 ax.set_xticks(range(4));ax.set_xticklabels(labels);ax.set(ylabel='Matches among 100 records',ylim=(0,110))
 for i,v in enumerate(vals):ax.text(i,v+2,str(v)+'/100',ha='center')
 detail='Strict by episode (20 each): '+', '.join(str(r['matches'])+'/20' for r in byep)
 fig.text(.5,.065,detail,ha='center',fontsize=8);save(fig,'offline_consistency')
 (out/'plot_manifest.json').write_text(json.dumps({'status':'EXPORTED','input_sha256':used,'kind':'New CSV-based numerical reconstructions; not pixel-identical manuscript originals','uncertainty':'Dynamic curve bands: sample SD across episodes; action percentages: unweighted episode means, descriptive; count charts: census of saved records','alignment':'Single plot-area figures; comparable multi-panel alignment not applicable','panel_count':1},indent=2),encoding='utf-8')
 print('Exported four CSV-based figures to',out)
if __name__=='__main__':main()
