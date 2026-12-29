"""Trial PK-1121 vs 1509 grain classifier.
train:   python3 rice.py train
predict: python3 rice.py predict photo.jpg"""
import cv2, glob, sys, numpy as np, joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict

def features(img, c):
    mask=np.zeros(img.shape[:2],np.uint8); cv2.drawContours(mask,[c],-1,255,-1)
    mask=cv2.erode(mask,np.ones((5,5),np.uint8))
    g=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)[mask>0].astype(float)
    lab=cv2.cvtColor(img,cv2.COLOR_BGR2LAB)[mask>0].astype(float)
    a=cv2.contourArea(c); (w,h)=cv2.minAreaRect(c)[1]; L,W=max(w,h),min(w,h)
    hull=cv2.convexHull(c)
    return [L/W, a/(L*W), a/cv2.contourArea(hull), cv2.arcLength(c,True)**2/a,
            g.std()/g.mean(), np.percentile(g,90)/g.mean(), np.percentile(g,10)/g.mean(),
            lab[:,1].mean(), lab[:,2].mean()]

def segment(img):
    g=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    bg=cv2.morphologyEx(g,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(101,101)))
    _,m=cv2.threshold(cv2.subtract(g,bg),0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    m=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((5,5),np.uint8))
    cs=[c for c in cv2.findContours(m,0,2)[0] if cv2.contourArea(c)>500]
    if not cs: return []
    med=np.median([cv2.contourArea(c) for c in cs]); out=[]
    for c in cs:
        a=cv2.contourArea(c); w,h=cv2.minAreaRect(c)[1]
        if 0.7*med<a<1.4*med and 2.8<max(w,h)/max(1,min(w,h))<7 and a/cv2.contourArea(cv2.convexHull(c))>0.93:
            out.append(c)
    return out

def train():
    X,y=[],[]
    for label,dirs in [("PK-1121",["../PK-1121"]),("cat-1509",["../1509","../1509_b"])]:
        for d in dirs:
            for f in glob.glob(d+"/*.png"):
                im=cv2.copyMakeBorder(cv2.imread(f),3,3,3,3,0)
                m=(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)>0).astype(np.uint8)
                c=max(cv2.findContours(m,0,2)[0],key=cv2.contourArea)
                X.append(features(im,c)); y.append(label)
    X,y=np.array(X),np.array(y,dtype=object)
    clf=RandomForestClassifier(300,class_weight="balanced",random_state=0)
    cv=StratifiedKFold(5,shuffle=True,random_state=0)
    for name,cols in [("all features",slice(None)),("no colour",slice(0,7)),("shape only",slice(0,4))]:
        p=cross_val_predict(clf,X[:,cols],y,cv=cv)
        print(name,{l:f"{(p[y==l]==l).sum()}/{(y==l).sum()}" for l in ["PK-1121","cat-1509"]})
    joblib.dump(clf.fit(X,y),"model.joblib")

def predict(path):
    clf=joblib.load("model.joblib"); im=cv2.imread(path); cs=segment(im)
    if not cs: print(path,"no separate grains found"); return
    p=clf.predict(np.array([features(im,c) for c in cs]))
    print("TRIAL ONLY: about 55% balanced accuracy in testing (50% = guessing)")
    print(len(p),"separate grains measured (touching grains skipped)")
    for l in clf.classes_: print(f"  {l}: {100*(p==l).mean():.0f}%")

if __name__=="__main__":
    train() if sys.argv[1]=="train" else predict(sys.argv[2])
