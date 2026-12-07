# VASP 计算脚本与输入模板 / VASP Workflow Scripts & Input Templates

作者 / Author: Ruck  
更新时间 / Updated: 2026-12-07

本目录提供高通量 JMXDB 构建与未见金属对多物理验证所使用的 VASP 6.3.0 脚本与标准 `INCAR` 模板（仅包含开放脚本与参数配置，**不包含** VASP 商业可执行文件或专有赝势 `POTCAR`）。

This directory provides the VASP 6.3.0 submission scripts and standard `INCAR` templates used for high-throughput JMXDB construction and extended multi-physics validation (open scripts and input templates only; **no** proprietary VASP binaries or `POTCAR` files are included).

## 目录结构 / Directory layout

- [`Relax/bash-relax.sh`](Relax/bash-relax.sh)：Slurm 集群高通量两阶段固定 $c$ 轴面内弛豫脚本（通过 `OPTCELL` 与 `vasp_std_optcell` 冻结 $c = 30.0\text{ \AA}$）。
- [`Static＆Band/bash-static.sh`](Static＆Band/bash-static.sh)：高通量静态自洽与 450 点 $M\text{--}K\text{--}\Gamma\text{--}M$ 能带计算脚本（提取 `LOCPOT`、`ELFCAR`、`CHGCAR`、`PROCAR`、`DOSCAR`）。
- [`validation_templates/`](validation_templates/)：单侧 Janus MXene 精细验证标准 `INCAR` / `OPTCELL` 模板：
  - `OPTCELL_2D_xy_only`：固定 $c$ 轴（仅弛豫面内 $a,b$）的 `OPTCELL` 约束矩阵；
  - `constr_cell_relax_patch_guide.md`：VASP `constr_cell_relax.F` 固定 $c$ 轴面内弛豫补丁说明（供读者自行在合法授权的 VASP 源码中编译 `vasp_std_optcell`）；
  - `INCAR_dipole_relax` / `INCAR_dipole_static`：偶极修正 PBE+D3 精弛豫与静态计算模板（`ENCUT = 520`, `IDIPOL = 3`, `LDIPOL = .TRUE.`）；
  - `INCAR_parchg_gamma`：$\Gamma$ 点分波电荷密度（`PARCHG`）模板，用于实空间验证真空悬浮 NFE 态；
  - `INCAR_hse06_dipole`：杂化泛函 HSE06 静态偶极修正模板；
  - `INCAR_soc_dipole`：非共线自旋轨道耦合（SOC / Rashba 劈裂）偶极修正模板；
  - `INCAR_mag_2x1_dftU`：$2\times 1$ 超胞铁磁/条纹反铁磁与 Dudarev DFT+$U$（$U_{\mathrm{eff}} = 3.0\text{ eV}$）模板；
  - `INCAR_gamma_phonon`：$\Gamma$ 点有限位移光学声子检验模板（`IBRION = 5`, `NFREE = 2`, `POTIM = 0.015`）。
