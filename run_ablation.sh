#campaign-size ablation runs
for f in 0.04 0.2 0.5; do for m in mace mattersim orb_alex; do echo "$m $f"; done; done | xargs -P 4 -n 2 sh -c 'python3 hulls_aware.py $0 $1 > ablation_$0_$1.log 2>&1'
