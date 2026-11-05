# Eigen 3.4.0

来源：[官方3.4.0标签](https://gitlab.com/libeigen/eigen/-/tags/3.4.0)，发布提交`3147391d946bb4b6c68edd901f2add6ac1f31f8c`。

官方源码包：`https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz`，SHA-256：`8586084f71f9bde545ee7fa6d00288b264a2b7ac3607b974e54d13e7162c1c72`。

保留未修改的`Eigen/`头文件和全部`COPYING*`许可文件。使用处定义`EIGEN_MPL2_ONLY`；仅引入SparseLU/COLAMD，供局部水文线性方程求解，未安装到系统或Python环境。

接口依据：[SparseLU官方说明](https://libeigen.gitlab.io/eigen/docs-3.4/classEigen_1_1SparseLU.html)。压缩列格式的符号分析在图结构改变时重建，数值分解逐牛顿步更新，解仍由原控制体守恒残差验证。
