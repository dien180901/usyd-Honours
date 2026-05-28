## Acknowledgement of AI Assistance

Parts of the code in this repository were developed with assistance from ChatGPT, including support for drafting, debugging, and refactoring code. All code was reviewed, adapted, and tested by the author, who remains responsible for the final implementation.


## Data and Experiment Results

The `Data/` and `Experiments/` folders are not included in this repository because they contain large datasets and generated result files that exceed GitHub's file-size limits.

Download them here:

- [Download Data folder](https://drive.google.com/file/d/1QIuKN8NdPmUX383tOFu7WR2CojhY9-Ls/view?usp=sharing)
- [Download Experiments/results folder](https://drive.google.com/file/d/1OTwSoCcFCWnYWp20oV2aa7-VXCnrGIlD/view?usp=sharing)

After downloading, place the folders in the root of this project:

```text
Honours_Project/
├── Data/
├── Experiments/
├── functions/
├── README.md
└── ...
```

## Set Cover Experiments

The main function for running the streaming set cover experiments is `Main_Experiment_Set_Cover()`. This function runs the Greedy, D1, and SSY algorithms, as described in the experimental section of the thesis.


The results are saved in:

`Experiments/LAA_vs_Greedy_Set_Cover`

This folder contains results for both real and generated data. Each experiment result folder includes:

- `random_bits/`: stores the random bits used to generate predictions, which allows the experiments to be reproduced.
- `solutions/`: stores the solutions produced by the algorithms.
- `summary.csv`: contains the summary information for the experiment results.

## Streaming Set Coverage Experiments

The streaming set coverage experiments are run using three main functions:

- `MV_Vs_Greedy_Algorithms_Compare_No_Shuffle()`: compares MV and Greedy without shuffling the input sets.
- `MV_Vs_Greedy_Algorithms_Compare_with_Shuffling()`: compares MV and Greedy after randomly shuffling the input sets.
- `Extract_LAA_From_MV_Greedy_CSV()`: uses the MV/Greedy CSV results to run the LAA experiment with different oracle and LAA epsilon values.

The shuffle experiment saves the results to:

`Experiments/MV_vs_Greedy/100_sets_MV_VS_Greedy_shuffled.csv`

The no-shuffle experiment saves the results to:

`Experiments/MV_vs_Greedy/100_sets_MV_VS_Greedy_no_shuffle.csv`

## Generating Plots

The function `all_plotting_test()` is used to generate all experiment plots.

Before running the function, create an output folder named:

`test`

Then run:

```python
all_plotting_test()
