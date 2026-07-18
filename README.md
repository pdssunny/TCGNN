# TC-GNN: A Hybrid Graph Convolutional-Transformer Framework for Molecular Property Prediction
As an hybrid graph modeling framework, TC-GNN integrates the local structural extraction advantage of Graph Convolutional Networks and the long-range dependency capture capability of Transformer, aiming to achieve high-precision and efficient prediction of diverse molecular properties across mainstream molecular datasets (e.g., BACE, BBBP, ESOL).

## Requirements

- Python == 3.9.19
- pytorch == 2.0.0 + cuda == 11.1
- pandas ==  2.2.2
- numpy == 1.26.4

Install dependencies via pip:
```bash
pip install torch numpy pandas
```

## File Structure
```
TC-GNN/             # Root directory containing all code and data files for the project
├── data/                       # Directory for storing datasets, including multiple common drug-target affinity benchmark datasets
│   ├── benchmark/              # 10 molecular property datasets (e.g., ESOL, BBBP)
│   ├── BreastCellLines/        # Breast cancer cell line datasets
│   ├── CYP/                    # CYP datasets
├── train_TCGNN.py              # Core script to train the TC-GNN model for  Molecular Property Prediction
├── TCGNN.py                    # Full implementation of the proposed TC-GNN framework
├── util.py                     # Common helper and tool functions for the TC-GNN framework
├── sampled_softmax.py          # Implementation of efficient sampled softmax loss module        
└── README.md                   # Project documentation, including environment configuration, usage instructions, file structure, etc.
```

## Quick Start
python train_TCGNN.py --dataset BACE --batch_size 10 --ff_hidden_size 1024 --fold_idx 1 --num_neighbors 8 --num_epochs 100 --num_timesteps 4 --learning_rate 0.0005 --model_name BACE_fold1_1024_8_idx0_4_1


## Citation
If you use MambaTransDTA in your research, please cite our paper:
```
Liguo Xing, Wenjian Li, Jianxi Wang, Miao Huang and Xinpo Lou. TC-GNN: A Hybrid Graph Convolutional-Transformer Framework for Molecular Property Prediction. [Journal/Conference Name, Year].
```


## Contact
For questions or issues, please contact:
- Xinpo Lou: [louxinpo@qq.com](mailto:louxinpo@pp.com)



## License
This project is licensed under the MIT License. See `LICENSE` for details.

