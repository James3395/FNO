# 9 例细网格 CFD 原始数据与运行记录

## 内容
- cases/<case>/coarse|medium|fine/ : 完整 OpenFOAM 算例目录（0/、constant/polyMesh、system/、终场时间目录、postProcessing 采样）
- cases/<case>/logs/ : checkMesh、decomposePar、每 500 步 simpleFoam 块日志、forceCoeffs/forces 快照、收敛 CSV/进度 JSON、采样日志
- cases/<case>/run_meta_{coarse,medium,fine}.json : 每级迭代数、残差、CL/CD、网格单元数、收敛判定
- cases/<case>/geometry_validation_*.json : 几何校验
- pipeline/ : 求解与导出脚本（run_case.py、prepare_case.py、export_cases.py 等）
- template/ : 算例模板（0/、constant/、system/、airfoil_template.geo）
- airfoils/coord_seligFmt/ : UIUC 翼型坐标

## 复现方式
1. 安装 OpenFOAM 5.x 与 gmsh 4.8.x
2. source /opt/finecfd/env.sh（或等价 OpenFOAM 环境）
3. python3 pipeline/run_case.py --case <case> --level medium --work-root . --ranks 8
4. python3 pipeline/export_cases.py --work-root . --dataset <npz dir> --airfoils airfoils/coord_seligFmt --output <out> --cases ...

## 说明
- ag09_2028_-174 additionally contains the fine level (23500 iterations converged) for three-level observation
- all 9 cases satisfy coarse/medium residual<=1e-6 and final-50 CL/CD relative span<=0.1%
