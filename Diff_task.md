## Main Loop

More details please refer to the [DiffPFM](./DiffPFM.pdf)

## Task

1. Split the main loop from origin code.
2. Define the gradient variables.
3. Tune the pipeline and remove the mac_u.
4. Design the advance process: t -> t+1.
5. Change to the particle viewspace.
6. Change the interpolation code implementation.
7. Keep the long term gradient backpropagation stable.
8. **clear gradient** !

## Problem&Solution

In the process of building DiffPFM, I encountered many problems and overcome these difficulties one by one. I recorded them in [DiffPFM实验记录](https://sjtu.feishu.cn/docx/FagXd69uQo4PU5xjQOZcR9vindb?from=from_copylink).
