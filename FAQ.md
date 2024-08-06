A collection of interesting questions/discussions that aid in my understanding of SHAP as a whole (in terms of the theory, and the library itself).
May or may not be covered in the official SHAP documentation

1. Why SHAP values for TreeExplainer lie outside of `[-1, 1]` in classification?
  - Ref: [GH#350](https://github.com/slundberg/shap/issues/350), [GH#29](https://github.com/shap/shap/issues/29)
  - For binary classification, the predicted probability is `logit( local_contributions_sum + expected_value )` 
  - TreeSHAP explains the output of the trees. In XGBoost, the raw model output is in the log-odds space, not probability space, hence so are the SHAP values. The raw model output (values in the leaves) is only converted to probability later on using `logit(raw_value)`. In code, this is `scipy.special.expit(raw_value)`.

1. What is the expected value?
  - Ref: [GH#352](https://github.com/slundberg/shap/issues/352), [GH#29 (comment)](https://github.com/shap/shap/issues/29#issuecomment-388121951) (xgboost-specific)
  - The conceptual understanding is: "the value that would be predicted if we did not know any features [for] the current output" - which is just the mean prediction, or mean(yhat) = sum(yhat_i)/N for all rows x_i. A couple of caveats below.
  - In practice, which "space" (log-odds,probability,etc.) the value is in depends on the `model_output` of the explainer.
  - For multi-class outputs, the expected values will be a list/array, one for each class. Then the shap_values will also be an list of arrays correspondingly.
  - Note that in some cases, when the expected value does not equal the mean(), it is because a masker is involved. See for `LinearExplainer` ([SO1](https://stackoverflow.com/a/78797617)), `TreeExplainer` ([GH#1082](https://github.com/shap/shap/issues/1082)), ...

1. How to explain in probability space? SHAP values are defined w.r.t. the margin for xgboost, not probabilities by default.
  - Ref: [GH#29 (comment)](https://github.com/slundberg/shap/issues/29#issuecomment-371877433)
  - Some kind of approximation is required because of the non-linearity of the logit function. (now implemented with `model_output="probability"`)
  - Scott: `model_output=probability` actually rescales the SHAP values to be in the probability space directly. This is a bit of an approximation since it uses the Deep SHAP rescaling approach on the link function after using the exact Tree SHAP algorithm on the margin output of the trees. The reason it only works with "interventional" feature perturbation is that we have to rescale individually per background reference sample, and the "tree_path_dependent" perturbation method can't as easily decompose into a computation on individual background samples.
  - Scott: Note that for visualization you can also just change the axis using the link option for the `force_plot`. Changing the axis really makes the most sense in my opinion since adding and subtracting probabilities is typically not a great idea.
  - Ref: [GH#168](https://github.com/slundberg/shap/issues/168)
  - For sklearn random forests shap values (+expected value) do sum to the probability because that is what the trees
output. But for XGBoost they sum to the margin output of the model

1. Difference between interpreting in probability v.s. in log-odds
  - Ref: [GH#29 (comment)](https://github.com/slundberg/shap/issues/29#issuecomment-388001229)
  - Ref: [GH#963 (comment)](https://github.com/slundberg/shap/issues/963#issuecomment-569832960)
  - [Ref notebook](https://shap.readthedocs.io/en/latest/example_notebooks/tabular_examples/model_agnostic/Squashing%20Effect.html) Using probability to explain means that you care equally about the features that bring you from `99% -> 99.9%` as those that bring you from `50% -> 55%`. If you choose to explain in the margin space, then the explanations you get are more geared towards features that bring `50% -> 55%`.

1. True to data vs True to model
  - [GH#288](https://github.com/slundberg/shap/issues/288)
  - [GH#1120](https://github.com/slundberg/shap/issues/1120)

1. XGBoost base value (last column of the shap values) is not the average of the raw output of XGboost over the background dataset (usually, this is the training set).
  - https://github.com/slundberg/shap/issues/29#issuecomment-388121951



* XGBClassifier, binary classification, model_output="raw"
  - returns the base_value and shap values relative to the class=1. To get explanations & plots for class=0, you can use `-shap_values` and `1-base_value`.


TODO readings:
* https://summer-hu-92978.medium.com/complete-shap-tutorial-for-model-explanation-part-3-kernelshap-4859186dc8be
* https://data4thought.com/kernel_shap.html
* https://christophm.github.io/interpretable-ml-book/shap.html
* Explainable AI for trees: https://arxiv.org/pdf/1905.04610.pdf
* Consistent feature attribution TreeSHAP: https://arxiv.org/pdf/1802.03888.pdf
* Paper covering SHAP and Kernel SHAP method, and its limitations: https://www.sciencedirect.com/science/article/pii/S0004370221000539
* https://hughchen.github.io/its_blog/index.html
