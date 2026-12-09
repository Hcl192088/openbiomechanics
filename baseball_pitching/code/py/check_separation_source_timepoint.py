# Check: torso|pelvis partial r of arm posture at FP vs at max separation (reads separation_sources_outputs/per_pitch.csv). Run from code/py.
import pandas as pd, numpy as np
d=pd.read_csv("separation_sources_outputs/per_pitch.csv")
def pr(df,x,y,z):
    r=lambda a,b: np.corrcoef(df[a],df[b])[0,1]
    rxy,rxz,ryz=r(x,y),r(x,z),r(y,z)
    return (rxy-rxz*ryz)/np.sqrt((1-rxz**2)*(1-ryz**2))
m=d.groupby("session").mean(numeric_only=True)
w=d.copy(); cols=["torso_fp","pelvis_fp","torso_at_maxsep","pelvis_at_maxsep","shoulder_ha_fp","glove_shoulder_abd_fp","glove_arm_height_fp"]
w[cols]=d[cols]-d.groupby("session")[cols].transform("mean")
for c in ["shoulder_ha_fp","glove_shoulder_abd_fp","glove_arm_height_fp"]:
    print(c, "FP btw %.3f win %.3f | maxsep btw %.3f win %.3f"%(pr(m,c,"torso_fp","pelvis_fp"),pr(w,c,"torso_fp","pelvis_fp"),pr(m,c,"torso_at_maxsep","pelvis_at_maxsep"),pr(w,c,"torso_at_maxsep","pelvis_at_maxsep")))
print("r(pelvis_fp,torso_fp) btw %.3f"%m[["pelvis_fp","torso_fp"]].corr().iloc[0,1])
print("sign check: mean torso_fp %.1f pelvis_fp %.1f sep_fp %.1f"%(d.torso_fp.mean(),d.pelvis_fp.mean(),d.sep_fp.mean()))
