#!/bin/bash
#SBATCH --job-name=260t2
#SBATCH --partition=alpha 
#SBATCH --account=p_lv_dda_26 
#SBATCH --nodes=1
#SBATCH --gres=gpu:1            
#SBATCH --cpus-per-task=4
#SBATCH --mem=120G
#SBATCH --time=4:00:00          
#SBATCH --output=log/260t-%j.out 

module purge
cd /home/yuzh952h/workspaces/horse/yuzh952h-cb/
source env.sh
source myenv/bin/activate
cd CitationBias
python playground.py