import pandas as pd, numpy as np
from compare_models import models, seeds, sizes, units, splits
from pathlib import Path
Path("reports").mkdir(exist_ok=True)
names='OLS|Ridge|Lasso|Elastic net|PLS|SGD|Linear SVR|RFF ridge|Decision tree|Random forest|Extra Trees|Hist. boosting|XGBoost|LightGBM|CatBoost|MLP|ResNet|SIREN|Fourier network|GCN'.split('|')
families={'Linear':range(1,8),'Kernel approximation':[8],'Trees and boosting':range(9,16),'Dense neural networks':range(16,20),'Graph neural network':[20]}
D=pd.concat([pd.read_csv('results/'+m+'/metrics.csv',float_precision='round_trip').assign(model=i) for i,m in enumerate(models,1)])
D['l2']=D.rmse*np.sqrt(D.split.map({'internal':19452,'external':8}))
D['rank']=D.groupby(['target','split','n_train','seed']).rmse.rank()
def subset(p,n=90790):return D[(D.split==p)&(D.n_train==n)]
def ranks(d):return d.pivot_table(index='model',columns='seed',values='rank')[seeds].assign(avg=lambda x:x.mean(axis=1)).sort_values('avg')
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.utils import simpleSplit
from reportlab.lib.colors import HexColor
for f,b in [('R',''),('B','-Bold')]:fm.registerFont(TTFont(f,'/usr/share/fonts/truetype/dejavu/DejaVuSans'+b+'.ttf'))
c=Canvas('reports/Molecular_Benchmark.pdf',pagesize=(620,830))
c.setTitle('Predicting molecular properties | A QM9 benchmark')
c.setAuthor('Harshith Tata')
ink='#112E42'; teal='#00756C'; blue='#3557A0'; gray='#456073'; pale='#E2F4F0'; white='#FFFFFF'; gold='#A34C24'
def box(x,y,w,h,col):
 c.setFillColor(HexColor(col));c.rect(x,830-y-h,w,h,fill=1,stroke=0)
def tx(x,y,v,z=10,b=False,col=ink,right=False):
 f='B' if b else 'R';v=str(v);w=fm.stringWidth(v,f,z)
 assert (x-w>=0 if right else x+w<613),(v,x+w)
 c.setFillColor(HexColor(col));c.setFont(f,z);(c.drawRightString if right else c.drawString)(x,830-y,v)
def para(y,s,z=10.6,x=36,w=548):
 for line in simpleSplit(s,'R',z,w):
  tx(x,y,line,z,False,gray);y+=z*1.52
 return y
def page(k,t,sub):
 if c.getPageNumber()>1 or globals().get('started'):c.showPage()
 globals()['started']=1
 box(36,27,23,5,teal);tx(69,33,k.upper(),9,1,teal);tx(584,33,'MOLECULAR ML    /    QM9',8,1,gray,1)
 tx(36,77,t,23,1);tx(36,101,sub,10,False,gray)
 box(36,785,548,1,pale);tx(36,805,'HARSHITH TATA     /     COMPUTATIONAL PHYSICAL CHEMISTRY',8,1,gray);tx(584,805,'%02d'%c.getPageNumber(),9,1,teal,1)
def row(y,vals,widths,h=22,head=False,hi=False,z=9):
 x=36;box(x,y,sum(widths),h,ink if head else pale if hi else '#F3F7FA' if int(y/h)%2 else white)
 for j,(v,w) in enumerate(zip(vals,widths)):
  bold=head or hi or j==0
  assert fm.stringWidth(str(v),'B' if bold else 'R',z)<w-6,(v,w)
  tx(x+w-5 if j else x+5,y+h/2+z*.34,v,z,bold,white if head else teal if hi else ink,j>0);x+=w
def name(i):return names[int(i)-1]
def mid(i):return 'M%02d'%i
titles=['Zero-point vibrational energy','Heat capacity at constant volume','Dipole moment','HOMO–LUMO gap','Isotropic polarizability']
short=['ZPVE','Heat capacity','Dipole','Orbital gap','Polarizability']
def by(d,t):return d[d.target==t].groupby('model').rmse.mean().sort_values()
page('01   /   Research brief','Predicting molecular properties','A comparison of 20 learning algorithms across five QM9 properties and six training sizes')
box(36,128,548,142,ink)
tx(54,158,'FULL TRAINING SET    /    90,790 MOLECULES',9,1,'#7DDCCD')
tx(54,198,'ResNet leads across all five seeds',23,1,white)
tx(54,229,'Mean rank of 2.16 across 25 property–seed comparisons, ahead of',11,False,white)
tx(54,247,'XGBoost at 3.20 and the graph convolutional network at 3.96.',11,False,white)
tx(36,309,'Does the same model work best for every property?',14,1)
para(334,'ResNet gives the lowest mean error for vibrational energy, heat capacity and polarizability. The graph convolutional network (GCN) leads for dipole moment and the orbital gap. A single overall ranking hides those differences.')
w=[121,102,85,80,80,80]
row(399,['Property','Unit','Leader','RMSE','L2','Runner-up'],w,25,1)
for j,t in enumerate(units):
 a=by(subset('internal'),t);row(424+j*27,[short[j],units[t],name(a.index[0]),f'{a.iloc[0]:.4f}',f'{a.iloc[0]*19452**.5:.2f}',name(a.index[1])],w,27,hi=j in [2,3])
para(579,'Mean errors over five seeds on 19,452 held-out molecules. Shading marks GCN wins.',9)
tx(36,625,'Training size changes the choice',14,1)
para(651,'XGBoost leads at 8,000, 32,000 and 64,000 training molecules. Giving all six sizes equal weight puts it first overall at 3.35. For a full-data prediction task, ResNet is the stronger default by mean rank.')
tx(36,741,'READING GUIDE',8,1,teal)
tx(36,761,'02  Methods     03–04  Rankings     05  Families     06  Learning curves     07–16  Seed tables',9)
page('02   /   Study design','What the benchmark measures','The primary endpoint is property prediction on a held-out QM9 connectivity split.')
for y,t,s in [
(143,'Molecules and reference values','QM9 supplies calculated molecular properties and optimized geometries. Grouping by non-isomeric canonical SMILES keeps a connectivity group in one partition. The manifests list 90,790 training, 19,457 validation and 19,452 internal test molecules. The validation set does not enter these rankings.'),
(255,'Matched comparisons','Each seed defines nested training samples of 500, 2,000, 8,000, 32,000, 64,000 and 90,790 molecules. M01–M19 use composition, chemical descriptors, fingerprints and geometry features. M20 uses a molecular graph from relaxed SMILES. Its comparison includes the effect of representation.'),
(369,'How to read the errors','RMSE = √[Σ(prediction − reference)² / N]. Absolute L2 = √N × RMSE, reconstructed from the saved values. N is the number evaluated. Both measures rank models identically within a test set. Relative L2 requires reference norms. Raw L2 cannot be compared directly between panels of different sizes.'),
(483,'How to read the ranks','Rank the 20 errors for each property, size, seed and split, assigning average ranks to ties. Average the five property ranks per seed, then weight seeds equally. This avoids mixing physical units. Property winners use lowest mean RMSE. The full-size ranking is primary. The six-size average measures performance across budgets.'),
(611,'Limits of inference','Five seeds describe run variation on a shared test set. They are not independent test samples. Prior inspection makes these comparisons descriptive. The eight-molecule external panel is exploratory. Independent overlap and reference-method checks remain necessary before claiming transfer.')]:
 tx(36,y,t,13,1,teal);end=para(y+21,s,10);assert end<y+111,end
tx(36,740,'SOURCE    Ramakrishnan et al. (2014), Scientific Data 1, 140022. DOI 10.1038/sdata.2014.22',9,1)
tx(36,761,'Repository snapshot efd4294    /    20 metrics files    /    3,000 paired internal and external evaluations',9)
for p in splits:
 d=subset(p);r=ranks(d);allr=ranks(D[D.split==p])
 page('03   /   Internal test' if p=='internal' else '04   /   External panel','Full-size model ranking' if p=='internal' else 'Transfer to eight molecules',('QM9   •   19,452 molecules' if p=='internal' else 'SmallMoleculeTransfer-v1   •   exploratory')+'     /     Lower mean rank is better.')
 w=[156,51,51,51,51,51,65,72]
 row(130,['Model',*seeds,'Mean','All sizes'],w,23,1)
 for j,(i,a) in enumerate(r.iterrows()):
  row(153+j*24,[mid(i)+'  '+name(i),*[f'{v:.2f}' for v in a],f'{allr.loc[i,"avg"]:.2f}'],w,24,hi=j==0)
 para(657,'Each seed column averages five property ranks at 90,790 training molecules. The last column averages all 150 property–seed–size ranks per model.',9.5)
 para(710,'ResNet leads each seed. The gap between ResNet and XGBoost in mean ZPVE RMSE is only 0.0029 kcal/mol. Their ranks alone cannot establish a meaningful physical difference.' if p=='internal' else 'XGBoost leads each full-size seed here. Its orbital-gap RMSE rises from 0.306 eV internally to 2.081 eV on this panel. The changed molecular composition and small sample limit interpretation.')
page('05   /   Category leaders','Which model leads each family?','Full training size    /    Best global mean rank among members of each family')
for k,p in enumerate(splits):
 y=140+235*k;tx(36,y,p.upper(),10,1,teal)
 r=ranks(subset(p));w=[155,47,47,47,47,47,104,54]
 row(y+16,['Family',*seeds,'Leader','Rank'],w,24,1)
 for j,(f,ids) in enumerate(families.items()):
  a=r.loc[list(ids)];i=a.avg.idxmin()
  row(y+40+26*j,[f,*[mid(a[s].idxmin()) for s in seeds],name(i),f'{a.avg.min():.2f}'],w,26,hi=i==r.index[0],z=8.7)
tx(36,596,'Family definitions',13,1)
para(620,'M01–M07 are linear estimators, including PLS and Linear SVR. M08 approximates a kernel with random Fourier features. M09–M15 are trees and ensembles. M16–M19 are dense networks. M20 is a graph network. M08 and M20 are the only entrants in their families.')
para(720,'Seed columns identify the lowest mean rank within a family. Exact ties display the lowest model ID. Model IDs correspond to the two ranking tables.',9.5)
page('06   /   Data efficiency','How errors change with training size','Internal test    /    Five-seed mean RMSE in each property’s own units')
for i,col,x in [(17,teal,36),(13,gold,180),(20,blue,325)]:
 box(x,129,18,3,col);tx(x+24,134,name(i),10,1,col)
for j,t in enumerate(units):
 x=36+j%2*284;y=172+j//2*164
 tx(x,y,short[j]+'  ·  '+units[t],10,1)
 a=D[(D.split=='internal')&(D.target==t)].pivot_table(index='model',columns='n_train',values='rmse').loc[[17,13,20]]
 top=a.max().max()*1.08
 for u in [0,.5,1]:
  yy=y+109-82*u;box(x+43,yy,207,.6,'#CDDCE3');tx(x+38,yy+3,f'{top*u:.2f}',8,False,gray,1)
 for i,col in zip(a.index,[teal,gold,blue]):
  c.setStrokeColor(HexColor(col));c.setFillColor(HexColor(col));c.setLineWidth(1.6);pts=[]
  for l,v in enumerate(a.loc[i]):
   xx=x+45+l*40;yy=830-y-109+82*v/top
   if pts:c.line(*pts[-1],xx,yy)
   pts.append((xx,yy));c.circle(xx,yy,2.6,fill=1,stroke=0)
 for l,v in enumerate(['500','2k','8k','32k','64k','90.8k']):tx(x+36+l*40,y+125,v,7.5)
row(492,['Train','Leader','Rank'],[76,118,70],21,1)
for l,n in enumerate(sizes):
 r=ranks(subset('internal',n));row(513+l*21,[f'{n:,}',name(r.index[0]),f'{r.avg.min():.2f}'],[76,118,70],21)
para(677,'The curves follow the three highest-ranked models at full size. The table considers all 20 models at each size. Horizontal positions mark successive training budgets at equal spacing. Smaller training sets favor different methods, including Lasso at 2,000 molecules.')
page('07   /   Conclusion','Choosing a model for molecular prediction',
     '20 models    /    Five properties    /    Six training sizes    /    Five seeds    /    6,000 evaluations')
box(36,126,548,76,pale)
tx(50,150,'No single model led across all properties and training sizes.',12,1,teal)
para(171,'ResNet ranked first overall at full training size. XGBoost led when each training size had equal weight. The graph network achieved the lowest errors for two electronic properties.',10,50,518)

def conclusion_section(y, heading, body):
 tx(36,y,heading,12,1,ink)
 return para(y+21,body,10.5)+18

y=conclusion_section(232,'How the choice changes with training size',
    'With 90,790 training molecules, ResNet (M17) ranked first on the internal QM9 test set for each of the five seeds. Its mean rank was 2.16 across properties and seeds. It achieved the lowest mean RMSE for zero-point vibrational energy, constant-volume heat capacity and isotropic polarizability.')
y=para(y-7,'Across all six training sizes, XGBoost (M13) achieved the best mean rank of 3.35. This makes it a useful starting point when the amount of available data varies. At a specific training size, simpler models can still lead. For example, Lasso ranked first at 2,000 molecules.',10.5)+18
y=conclusion_section(y,'What molecular representation may explain',
    'The graph convolutional network (M20) achieved the lowest mean RMSE for dipole moment (0.7164 D) and the HOMO–LUMO gap (0.2440 eV). These results suggest that explicit atomic connectivity may help predict these properties. The graph model differed from the other models in both its inputs and architecture, so the benchmark cannot isolate the contribution of connectivity alone.')
y=conclusion_section(y,'Limits of the external evidence',
    'XGBoost also ranked first on the external panel at full training size. With only eight molecules, individual errors can strongly influence the ranking. Repeating training with five seeds measures sensitivity to training randomness on the same molecules. It leaves uncertainty about performance on new chemical families. QM9 uses computed reference values, so agreement with experiment remains an open question.')
y=conclusion_section(y,'Priorities for further study',
    'A larger independent test set with verified molecular identities and consistent reference methods would provide a stronger test of transfer. Comparing matched models with and without three-dimensional geometry could clarify which properties benefit from spatial information. Equivariant graph networks, physical constraints and uncertainty estimates could then be evaluated against the same baselines and experimental measurements.')
box(36,y,548,1,pale)
y=para(y+19,'The benchmark provides a reproducible way to choose a model for a specific property and training budget while keeping the test molecules, training subsets and scoring rules consistent across models.',10.5)
assert y < 785, y

for p in splits:
 d=subset(p)
 for j,t in enumerate(units):
  a=d[d.target==t];idx=by(d,t).index
  page('Appendix   /   '+p+'   /   '+str(j+1)+' of 5',titles[j],units[t]+'    /    90,790 training molecules    /    '+('19,452' if p=='internal' else '8')+' test molecules')
  tx(36,133,'Lowest mean RMSE    /    '+name(idx[0]),12,1,teal)
  tx(36,156,'Each seed shows RMSE above absolute L2. The last two columns summarize the five seeds.',9)
  w=[116]+[59]*5+[72,65]
  row(175,['Model',*seeds,'Mean','SD'],w,23,1)
  b=a.pivot(index='model',columns='seed',values='rmse')[seeds]
  for k,i in enumerate(idx):
   y=198+k*26;box(36,y,548,26,pale if k==0 else '#F2F6FA' if k%2 else white)
   tx(40,y+16,mid(i)+' '+name(i),8,1)
   for l,metric in enumerate(['rmse','l2']):
    v=a[a.model==i].set_index('seed')[metric].loc[seeds]
    for h,val in enumerate([*v,v.mean(),v.std()]):
     win=h<5 and b.loc[i,seeds[h]]==b[seeds[h]].min()
     tx(31+sum(w[:h+2]),y+10+l*11,f'{val:.5g}',8,win,teal if win else gray if l else ink,1)
  para(741,'Bold teal numbers mark the lowest error in each seed. Rows follow unrounded mean RMSE. SD is the sample standard deviation across seeds. Displayed precision is five significant digits.',9)
c.save()
D[['model','split','target','n_train','seed','rmse','l2','rank','mae','r2','fit_s','predict_ms_per_molecule','peak_gb']].to_csv('reports/seed_metrics.csv',index=False,float_format='%.10g')
