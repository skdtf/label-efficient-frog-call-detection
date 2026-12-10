# label-efficient-frog-call-detection
Experts label frog calls by ear, often with several species calling at once. Can a pretrained model detect nine species in 3-second clips with fewer labels?

## Results

Frozen Perch 2.0 reached 0.878 macro AP with 91 training recordings. The scratch CNN reached 0.852 with 912. Both used 162 validation recordings. The three training budgets were 91, 228, and 912 recordings, with three seeds and a common test set of 538 recordings. Macro AP uses continuous scores. Macro F1 uses validation-selected thresholds for each of nine species.

## Reproduce the comparison

- Open MFCC.ipynb and CNN.ipynb for the baselines. The PANNs CNN10 and Perch 2.0 pipelines are under FrogCallProject/models.
- Use the fixed manifest, species order, splits, and budgets under FrogCallProject/data. Update the Colab audio path prefix for your environment while preserving clip IDs.
- Use FrogCallProject/shared_evaluation for the common evaluation procedure. Install numpy, pandas, and scikit-learn and run the tests from that directory.
- See Frog_Project_Audit for the final comparison, learning curve, compute costs, per-species results, and poster.
- The raw AnuraSet audio and large feature caches are available separately in the [project Drive folder](https://drive.google.com/drive/folders/1zVQboP3p_mZHJ3MEyFidyrOeCkHZhVU5). Drive permissions apply.

## Team

Yutian prepared the data and MFCC baseline. Abdullah trained the scratch CNN. Yuna implemented PANNs. Nithin implemented Perch. Srijan integrated evaluation and audited the results.
