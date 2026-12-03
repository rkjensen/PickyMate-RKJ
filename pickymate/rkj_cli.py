"""Command-line tools for STAR export and offline contextual features."""
import argparse
from . import relion, features

def main():
    parser=argparse.ArgumentParser(prog="pickymate-rkj")
    sub=parser.add_subparsers(dest="cmd",required=True)
    f=sub.add_parser("features")
    f.add_argument("working_dir")
    f.add_argument("tomogram")
    f.add_argument("--mask")
    f.add_argument("--axes")
    f.add_argument("--apix",type=float)
    f.add_argument("--radius",type=int,default=5)
    f.add_argument("--score-column")
    e=sub.add_parser("export")
    e.add_argument("manifest")
    e.add_argument("destination")
    e.add_argument("--class-set",action="append",default=[])
    e.add_argument("--separate-classes",action="store_true")
    h=sub.add_parser("prepare-slurm")
    h.add_argument("manifest")
    h.add_argument("destination")
    h.add_argument("--method",choices=["tomotwin","cryosiam"],required=True)
    h.add_argument("--model",required=True)
    h.add_argument("--model-python",required=True)
    h.add_argument("--repo-root",required=True)
    h.add_argument("--partition")
    h.add_argument("--account")
    h.add_argument("--gpu",default="gpu:1")
    h.add_argument("--cpus",type=int,default=4)
    h.add_argument("--memory",default="32G")
    h.add_argument("--walltime",default="02:00:00")
    h.add_argument("--parallel",type=int,default=4)
    h.add_argument("--batch-size",type=int)
    args=parser.parse_args()
    try:
        if args.cmd=="features":
            print(features.prepare(args.working_dir,args.tomogram,mask_path=args.mask,axes_path=args.axes,apix=args.apix,radius=args.radius,score_column=args.score_column))
        elif args.cmd=="prepare-slurm":
            from . import hpc
            print(hpc.prepare(args.manifest,args.destination,args.method,args.model,args.model_python,args.repo_root,
                              partition=args.partition,account=args.account,gpu=args.gpu,cpus=args.cpus,
                              memory=args.memory,walltime=args.walltime,parallel=args.parallel,batch_size=args.batch_size))
        else:
            from .session import Session
            session=Session.from_manifest(args.manifest)
            sets=None
            if args.class_set:
                sets={}
                for item in args.class_set:
                    name,num=item.rsplit("=",1)
                    if name in sets: raise ValueError("Duplicate set name.")
                    sets[name]=int(num)
            for path,n in relion.export_dataset([e.working_dir for e in session.entries],args.destination,sets,args.separate_classes):
                print(path,n)
    except (ValueError,OSError) as exc:
        parser.error(str(exc))
