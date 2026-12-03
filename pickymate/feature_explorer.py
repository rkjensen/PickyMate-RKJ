"""Read-only feature exploration and linked particle selection."""
from pathlib import Path
import numpy as np
import pandas as pd
from PySide6 import QtWidgets
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from . import relion


def table(win):
    recs=[dict(b.record(),set=win.sets[b.classid]) for b in win.boxes]
    df=pd.DataFrame(recs)
    if df.empty: raise ValueError("No particles.")
    df.rename(columns={"score":"rank_score"},inplace=True)
    file=Path(win.picksdir)/".rkj_features.csv"
    if file.exists():
        f=pd.read_csv(file).set_index("uid",verify_integrity=True).reindex(df.uid)
        valid=np.all(f[["x","y","z"]].to_numpy()==df[["x","y","z"]].to_numpy(),axis=1)
        for k in f.columns.difference(["x","y","z"]):
            if k not in df:
                df[k]=pd.to_numeric(f[k],errors="coerce").to_numpy()
                df.loc[~valid,k]=np.nan
    originals=relion.source_rows(win.picksdir,recs)
    for k in ("rlnAutopickFigureOfMerit","rlnLogLikeliContribution","rlnMaxValueProbDistribution"):
        a=pd.to_numeric(pd.Series([originals.get(u,{}).get(k) for u in df.uid]),errors="coerce")
        if a.notna().any():df[k]=a
    return df


def filter_rows(df, ranges):
    valid=np.ones(len(df),bool)
    for name,(lo,hi) in ranges.items():
        a=pd.to_numeric(df[name],errors="coerce").to_numpy(float)
        valid &= np.isfinite(a)&(a>=lo)&(a<=hi)
    return valid


def dialog(win):
    try: df=table(win)
    except (ValueError,OSError) as exc:
        QtWidgets.QMessageBox.warning(win,"Feature explorer",str(exc));return
    keys=[k for k in df if k not in ("uid","embedding_row","set") and pd.to_numeric(df[k],errors="coerce").notna().any()]
    dlg=QtWidgets.QDialog(win);dlg.setWindowTitle("Particle feature explorer")
    layout=QtWidgets.QVBoxLayout(dlg)
    form=QtWidgets.QGridLayout();layout.addLayout(form)
    combos=[]; bounds=[]
    for i in range(2):
        combo=QtWidgets.QComboBox();combo.addItems(keys);combo.setCurrentIndex(min(i,len(keys)-1));combos.append(combo)
        lo=QtWidgets.QDoubleSpinBox();hi=QtWidgets.QDoubleSpinBox()
        for b in (lo,hi):b.setDecimals(6);b.setRange(-1e15,1e15);b.setKeyboardTracking(False)
        bounds.append((lo,hi))
        form.addWidget(combo,i,0);form.addWidget(lo,i,1);form.addWidget(hi,i,2)
    fig=Figure(figsize=(8,5));canvas=FigureCanvasQTAgg(fig);layout.addWidget(canvas)
    label=QtWidgets.QLabel();layout.addWidget(label)
    state={"mask":np.ones(len(df),bool)}
    def redraw(*_):
        x,y=[c.currentText() for c in combos]
        ranges={}
        for k,(lo,hi) in zip((x,y),bounds):
            a,b=lo.value(),hi.value()
            if k in ranges:a,b=max(a,ranges[k][0]),min(b,ranges[k][1])
            ranges[k]=(a,b)
        mask=filter_rows(df,ranges);state["mask"]=mask
        fig.clear();ax=fig.add_subplot(211);hist=fig.add_subplot(212)
        # Bound rendering cost; filter still operates on ALL particles.
        ix=np.linspace(0,len(df)-1,min(len(df),20000),dtype=int)
        ax.scatter(df[x].iloc[ix],df[y].iloc[ix],c=np.where(mask[ix],"#269b6b","#999999"),s=5,alpha=.6)
        ax.set_xlabel(x);ax.set_ylabel(y)
        a=pd.to_numeric(df[x],errors="coerce").to_numpy(float)
        if np.isfinite(a).any():
            hist.hist(a[np.isfinite(a)],bins=50,color="#999999")
            hist.hist(a[mask],bins=50,color="#269b6b",alpha=.7)
        hist.set_xlabel(x);fig.tight_layout();canvas.draw_idle()
        label.setText(f"{mask.sum()} / {len(df)} selected (missing values excluded)")
    def reset(i):
        a=pd.to_numeric(df[combos[i].currentText()],errors="coerce").to_numpy(float);a=a[np.isfinite(a)]
        if not len(a):return
        for b,val in zip(bounds[i],(a.min(),a.max())):
            b.blockSignals(True);b.setValue(float(val));b.blockSignals(False)
        redraw()
    for i,c in enumerate(combos):
        c.currentIndexChanged.connect(lambda _,i=i:reset(i))
        for b in bounds[i]:b.valueChanged.connect(redraw)
    reset(0);reset(1)
    btn=QtWidgets.QPushButton("Apply selection to gallery and UMAP");layout.addWidget(btn)
    def apply():
        uids=df.uid[state["mask"]].astype(int).tolist()
        win.set_umap_selection(uids,from_map=True)
        win.boxesviewer.replace_selection(uids)
        dlg.accept()
    btn.clicked.connect(apply);dlg.resize(850,650);dlg.exec()
