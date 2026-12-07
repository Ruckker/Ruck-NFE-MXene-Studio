# Constrained In-Plane Cell Relaxation Patch (`OPTCELL` / `constr_cell_relax.F`)
# 二维材料固定 c 轴面内弛豫 VASP 补丁说明

在对含 30 Å 真空层的二维 Janus MXene 执行 `ISIF = 3` 弛豫时，若不约束 $z$ 方向应力分量，真空层高度 $c$ 会发生漂移甚至坍塌。本项目采用计算材料领域通用的 `OPTCELL` 补丁方式，在 VASP `src/constr_cell_relax.F` 中读取 3×3 整数掩码文件 `OPTCELL`（`1` 允许弛豫、`0` 冻结），编译为 `vasp_std_optcell`。

When running `ISIF = 3` structural relaxations on 2D Janus MXene monolayers with a 30.0 Å vacuum cell, unconstrained out-of-plane stress drifts the vacuum thickness $c$. We use the standard `OPTCELL` modification in VASP's `src/constr_cell_relax.F` to read a 3×3 integer mask (`1` = free, `0` = fixed) and compile `vasp_std_optcell`.

## 1. `OPTCELL` 掩码文件 / Mask file (`OPTCELL_2D_xy_only`)

```text
1 1 0
1 1 0
0 0 0
```

仅保留面内应力分量 $(xx, xy, yx, yy)$，严格冻结 $c$ 轴长度及 $xz/yz$ 倾斜分量。

## 2. `src/constr_cell_relax.F` 参考实现 / Reference Fortran routine

在合法授权的 VASP 6.3.0 源码中修改 `src/constr_cell_relax.F` 内的 `CONSTR_CELL_RELAX(FCELL)` 子例程（以下为开源标准接口逻辑，不含 VASP 专有源码）：

```fortran
SUBROUTINE CONSTR_CELL_RELAX(FCELL)
  USE prec
  REAL(q) :: FCELL(3,3)
  LOGICAL :: FILFLG
  INTEGER :: ICELL(3,3), I, J

  INQUIRE(FILE='OPTCELL', EXIST=FILFLG)
  IF (FILFLG) THEN
     OPEN(67, FILE='OPTCELL', STATUS='OLD')
     DO I = 1, 3
        READ(67, *) (ICELL(J, I), J = 1, 3)
     END DO
     CLOSE(67)
     DO I = 1, 3
        DO J = 1, 3
           IF (ICELL(J, I) == 0) FCELL(J, I) = 0.0_q
        END DO
     END DO
  END IF
END SUBROUTINE CONSTR_CELL_RELAX
```

## 3. 替代方案（无需重编 VASP）/ Alternative without recompiling VASP

若集群未安装 `vasp_std_optcell`，也可通过 `ASE` 的 `ExpCellFilter(atoms, mask=[True, True, False, False, False, True])` 驱动标准 `vasp_std`（或 CHGNet 预弛豫，见 `training/audits/benchmark_generator_lattice_baselines.py`）。
