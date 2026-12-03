"""Qt integration for dataset export and explicit multiclass review."""
from pathlib import Path
import numpy as np
from PySide6 import QtWidgets
from . import relion, features, multiclass


def export_dialog(win):
    names=sorted(set(win.sets.values())-{"Recycle Bin"})
    text,ok=QtWidgets.QInputDialog.getText(win,"Export reviewed sets","Leave blank for Confirmed (preserve class numbers). Otherwise Set=number, separated by commas. Current sets: "+", ".join(names),text="")
    if not ok: return
    try:
        classes=None
        if text.strip():
            classes={}
            for part in text.split(","):
                name,num=part.rsplit("=",1)
                name=name.strip()
                if not name or name in classes: raise ValueError("Set names must be distinct.")
                classes[name]=int(num)
        separate=False
        if classes:
            separate=QtWidgets.QMessageBox.question(win,"Separate classes","Write a separate STAR for each assigned class?",QtWidgets.QMessageBox.Yes|QtWidgets.QMessageBox.No)==QtWidgets.QMessageBox.Yes
        dest=QtWidgets.QFileDialog.getExistingDirectory(win,"Choose empty export directory")
        if not dest: return
        win.save_picks()
        dirs=[e.working_dir for e in win.session.entries] if win.session is not None else [win.picksdir]
        outputs=relion.export_dataset(dirs,dest,classes,separate)
        QtWidgets.QMessageBox.information(win,"Dataset export",f"Exported {sum(n for _,n in outputs)} particles in {len(outputs)} STAR file(s).")
    except (ValueError,OSError) as exc:
        QtWidgets.QMessageBox.critical(win,"Dataset export",str(exc))


def prediction_dialog(win):
    if not win.embedding_spaces:
        QtWidgets.QMessageBox.warning(win,"Classification","Attach embeddings first.")
        return
    names=list(win.sets.values())
    target,ok=QtWidgets.QInputDialog.getItem(win,"Classification","Unlabelled target set",names,0,False)
    if not ok: return
    labels,ok=QtWidgets.QInputDialog.getText(win,"Reference sets","Comma-separated labelled set names (may include Recycle Bin):",text="Confirmed, Recycle Bin")
    if not ok: return
    labels=[s.strip() for s in labels.split(",") if s.strip()]
    if target in labels or len(set(labels))!=len(labels) or len(labels)<2:
        QtWidgets.QMessageBox.warning(win,"Classification","Use two or more distinct references, separate from the target.")
        return
    space,ok=QtWidgets.QInputDialog.getItem(win,"Embedding","Embedding space",list(win.embedding_spaces),0,False)
    if not ok: return
    text,ok=QtWidgets.QInputDialog.getText(win,"Context","Optional comma-separated feature columns from .rkj_features.csv (blank: embeddings only):")
    if not ok: return
    cols=[s.strip() for s in text.split(",") if s.strip()]
    weight=1.
    if cols:
        weight,ok=QtWidgets.QInputDialog.getDouble(win,"Context","Context block weight",1.,0.,100.,2)
        if not ok: return
    pooled=win.session is not None and QtWidgets.QMessageBox.question(win,"References","Pool labelled sets from all session tomograms?",QtWidgets.QMessageBox.Yes|QtWidgets.QMessageBox.No)==QtWidgets.QMessageBox.Yes
    mode,ok=QtWidgets.QInputDialog.getItem(win,"Ranking","Sort target gallery by",["Uncertainty first","Highest confidence first"]+labels,0,False)
    if not ok: return
    out,_=QtWidgets.QFileDialog.getSaveFileName(win,"Save prediction CSV","","CSV (*.csv)")
    if not out: return
    if not out.lower().endswith(".csv"): out+=".csv"
    try:
        win.save_picks()
        a=win.embedding_spaces[space]["array"]
        targets=[(i,b) for i,b in enumerate(win.boxes) if win.sets[b.classid]==target and b.embedding_row is not None]
        if not targets: raise ValueError("Target has no embedded particles.")
        target_records=[b.record() for _,b in targets]
        tx=a[[b.embedding_row for _,b in targets]]
        tc=features.load_features(win.picksdir,target_records,cols)
        blocks,contexts,y=[],[],[]
        def collect(directory,array):
            all_records=features.read_records(directory)
            for r in labels:
                records=[x for x in all_records if x["set"]==r and x["embedding_row"] is not None]
                if not records: continue
                rows=[x["embedding_row"] for x in records]
                if min(rows)<0 or max(rows)>=len(array) or array.shape[1]!=a.shape[1]:
                    raise ValueError("Reference embedding row/dimension mismatch.")
                blocks.append(array[rows])
                contexts.append(features.load_features(directory,records,cols))
                y.extend([r]*len(rows))
        collect(win.picksdir,a)
        if pooled:
            for e in win.session.entries:
                if e.name==win.session_name: continue
                records=features.read_records(e.working_dir)
                if not any(r["set"] in labels and r["embedding_row"] is not None for r in records): continue
                arr,why=win.session._space_array(e,space)
                if arr is None: raise ValueError(f"{e.name}: {why}")
                collect(e.working_dir,arr)
        if not blocks or set(y)!=set(labels): raise ValueError("Some reference sets have no embedded labels.")
        pred=multiclass.predict(np.vstack(blocks),y,tx,np.vstack(contexts),tc,weight)
        for k in ("z","y","x","uid"):
            pred.insert(0,k,[r[k] for r in target_records])
        pred.to_csv(out,index=False)
        score=(-pred["uncertainty"] if mode=="Uncertainty first" else
               -pred["confidence"] if mode=="Highest confidence first" else -pred["p:"+mode])
        cid=targets[0][1].classid
        for b in win.boxes:
            if b.classid==cid: b.score=None
        for (_,b),s in zip(targets,score): b.score=float(s)
        win.save_picks(only={cid})
        win.boxesviewer.activate_class_tab(cid)
        win.boxesviewer.sort_active_tab_by_score()
        QtWidgets.QMessageBox.information(win,"Classification",f"Ranked {len(targets)} candidates; labels unchanged. Saved {out}. Scores are not calibrated probabilities.")
    except (ValueError,OSError,IndexError) as exc:
        QtWidgets.QMessageBox.critical(win,"Classification",str(exc))
