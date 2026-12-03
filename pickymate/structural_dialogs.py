"""Structural preview dialogs: computations operate on read-only snapshots."""
from pathlib import Path
import numpy as np
import mrcfile
from PySide6 import QtCore, QtWidgets
from . import relion, structural
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg


def selected(win):
    uids=set(win.boxesviewer.selected_uids()) or set(win.umap_selection)
    if not uids: raise ValueError("Select particles in the gallery or UMAP first.")
    return [b.record() for b in win.boxes if b.uid in uids]


def rotations(win, records, convention):
    if convention=="Unaligned": return None
    originals=relion.source_rows(win.picksdir,records)
    angles=[]
    for rec in records:
        row=originals.get(rec["uid"],{})
        try: a=[float(row["rlnAngle"+k]) for k in ("Rot","Tilt","Psi")]
        except (KeyError,ValueError,TypeError):
            raise ValueError("Every selected particle must have original finite STAR Euler angles.")
        if not np.isfinite(a).all(): raise ValueError("Nonfinite STAR angles.")
        angles.append(structural.rotation(a,"relion" if convention.startswith("RELION") else "active"))
    return np.asarray(angles)


class Worker(QtCore.QThread):
    result=QtCore.Signal(object)
    failure=QtCore.Signal(str)
    progress=QtCore.Signal(int)
    def __init__(self, func, parent=None):
        super().__init__(parent); self.func=func
    def run(self):
        try: self.result.emit(self.func(self.isInterruptionRequested,self.progress.emit))
        except Exception as exc: self.failure.emit(str(exc))


def run_worker(win, total, func):
    # Modal progress keeps the volume alive and prevents dataset edits while
    # the worker holds it. No widget access from the worker thread.
    dlg=QtWidgets.QProgressDialog("Computing preview…","Cancel",0,total,win)
    dlg.setWindowModality(QtCore.Qt.ApplicationModal); dlg.setMinimumDuration(0)
    dlg.setAutoClose(False); dlg.setAutoReset(False)
    worker=Worker(func,dlg); result=[]; errors=[]
    loop=QtCore.QEventLoop()
    worker.result.connect(result.append); worker.failure.connect(errors.append)
    worker.progress.connect(dlg.setValue)
    dlg.canceled.connect(worker.requestInterruption)
    worker.finished.connect(loop.quit)
    dlg.show(); worker.start(); loop.exec(); worker.wait(); dlg.close()
    if errors: raise ValueError(errors[0])
    if not result: raise ValueError("No result.")
    return result[0]


def preview(win, gallery=False):
    try:
        records=selected(win)
        if gallery and len(records)>96:
            raise ValueError("Select at most 96 particles for the aligned preview gallery.")
        size,ok=QtWidgets.QInputDialog.getInt(win,"Preview box","Box size (voxels)",32,4,128)
        if not ok:return
        conv,ok=QtWidgets.QInputDialog.getItem(win,"Orientation","Validate on asymmetric reference before using aligned mode:",["Unaligned","RELION intrinsic ZYZ transpose (experimental)","Active intrinsic ZYZ (alternative)"],0,False)
        if not ok:return
        matrices=rotations(win,records,conv)
        coords=[[r[k] for k in "xyz"] for r in records]
        vol=win.data.data
        if gallery:
            mode,ok=QtWidgets.QInputDialog.getItem(win,"Gallery","Projection",["XY central slice","XZ central slice","YZ central slice","XY mean projection"],0,False)
            if not ok:return
            def compute(cancel,progress):
                images=[]
                for i,xyz in enumerate(coords):
                    if cancel(): raise InterruptedError("Cancelled")
                    a,_=structural.aligned_crop(vol,xyz,size,None if matrices is None else matrices[i])
                    images.append(a[size//2] if mode.startswith("XY central") else a[:,size//2,:] if mode.startswith("XZ") else a[:,:,size//2] if mode.startswith("YZ") else a.mean(0))
                    progress(i+1)
                return images
            images=run_worker(win,len(coords),compute)
            fig=Figure(figsize=(10, min(12,2*np.ceil(len(images)/6))))
            for i,img in enumerate(images):
                ax=fig.add_subplot(int(np.ceil(len(images)/6)),6,i+1)
                ax.imshow(img,cmap="gray"); ax.set_title(str(records[i]["uid"]),fontsize=7); ax.axis("off")
            dlg=QtWidgets.QDialog(win); dlg.setWindowTitle("Particle preview gallery")
            layout=QtWidgets.QVBoxLayout(dlg); layout.addWidget(FigureCanvasQTAgg(fig)); dlg.resize(1000,700); dlg.exec()
        else:
            avg,weight=run_worker(win,len(coords),lambda cancel,progress:structural.average(vol,coords,size,matrices,cancel=cancel,progress=progress))
            fig=Figure(figsize=(9,3))
            for i,img in enumerate((avg[size//2],avg[:,size//2,:],avg[:,:,size//2])):
                ax=fig.add_subplot(1,3,i+1); ax.imshow(img,cmap="gray"); ax.set_title(("XY","XZ","YZ")[i]); ax.axis("off")
            dlg=QtWidgets.QDialog(win); dlg.setWindowTitle(f"Preview average: {len(coords)} particles")
            layout=QtWidgets.QVBoxLayout(dlg); layout.addWidget(FigureCanvasQTAgg(fig))
            layout.addWidget(QtWidgets.QLabel("Real-space support weighted; no CTF, dose or missing-wedge correction."))
            btn=QtWidgets.QPushButton("Export average and support MRC"); layout.addWidget(btn)
            def export():
                path,_=QtWidgets.QFileDialog.getSaveFileName(dlg,"Save average","","MRC (*.mrc)")
                if not path:return
                if not path.endswith(".mrc"):path+=".mrc"
                support=str(Path(path).with_suffix(""))+"_support.mrc"
                if Path(path).exists() or Path(support).exists():
                    QtWidgets.QMessageBox.warning(dlg,"Export","Choose unused filenames.");return
                try:
                    for p,a in ((path,avg),(support,weight)):
                        with mrcfile.new(p) as f:f.set_data(a);f.voxel_size=win.apix
                except OSError as e:QtWidgets.QMessageBox.critical(dlg,"Export",str(e))
            btn.clicked.connect(export); dlg.resize(850,400); dlg.exec()
    except (ValueError,OSError) as exc:QtWidgets.QMessageBox.warning(win,"Structural preview",str(exc))


def duplicates(win):
    try:
        records=selected(win)
        radius,ok=QtWidgets.QInputDialog.getDouble(win,"Duplicate preview","Minimum separation (Å)",50.,.1,10000.,2)
        if not ok:return
        # prefer lower current rank; if none, stable UID order. Never delete.
        records=sorted(records,key=lambda r:r["uid"])
        scores=[-r["score"] if r["score"] is not None and np.isfinite(r["score"]) else -1e100 for r in records]
        _,remove=structural.duplicate_candidates([[r[k]*win.apix for k in "xyz"] for r in records],radius,scores)
        win.boxesviewer.replace_selection([records[i]["uid"] for i in remove])
        QtWidgets.QMessageBox.information(win,"Duplicate preview",f"Selected {len(remove)} possible duplicates. Inspect before moving to Recycle Bin. Lower rank preferred; unranked ties use UID.")
    except (ValueError,OSError) as exc:QtWidgets.QMessageBox.warning(win,"Duplicate preview",str(exc))
