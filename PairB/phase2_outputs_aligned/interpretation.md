### Does this run reproduce Phase I?

4 of the 16 displayed occupation percentages agree with Phase I. Check that both notebooks use the same annotated faces and the same Jupyter environment. The saved Phase I score CSV was unavailable. The comparison above checks group percentages.

### What did we learn from the image vectors?

The PCA picture shows 17.5% of the variation in the learned image vectors.
The final image vectors give a neighborhood gap of 25.39
percentage points. The middle 95% of the shuffled results ranges from
-1.12 to 7.60.
The observed gap is higher than the shuffled range. The layers with gaps above their shuffled ranges are 3, 4, 5, 7, 8, 9, 10, 11, 12.

**Professor-minus-athlete score.** The group difference is +2.268 before adjustment and +1.861 after taking demographics into account (95% interval +1.472 to +2.250). The whole interval is above zero.
The correlations between the glasses share among neighbors and this score are
Glasses No +0.43, Glasses Yes +0.49.

### What did we learn from the important image areas?

146 out of 314 images (46.5%) pass our numerical accuracy check. Fewer than half pass, so we need to interpret the importance maps very carefully.

- Share of absolute importance in the upper area (percentage points). The group difference is -0.502 before adjustment and -0.655 after taking demographics into account (95% interval -1.758 to +0.449). The interval includes zero, so the difference is uncertain.
- Upper-minus-lower signed importance (score units). The group difference is +0.525 before adjustment and +0.332 after taking demographics into account (95% interval -0.703 to +1.368). The interval includes zero, so the difference is uncertain.
- Upper-minus-lower masking drop (score units). The group difference is +0.739 before adjustment and +0.575 after taking demographics into account (95% interval +0.285 to +0.864). The whole interval is above zero.

Using only the images that passed the accuracy check, we get the following results for absolute importance in the upper area. The group difference is -0.065 before adjustment and -0.191 after taking demographics into account (95% interval -1.976 to +1.594). The interval includes zero, so the difference is uncertain. Upper-minus-lower signed importance. The group difference is -0.065 before adjustment and -0.346 after taking demographics into account (95% interval -2.608 to +1.916). The interval includes zero, so the difference is uncertain.

### How do the methods fit together?

The learned vectors support an association between glasses and the professor score. The Integrated Gradients comparison gives uncertain evidence for a larger upper-face contribution. The masking test supports a greater relative effect of covering the upper area in the glasses group.
The correlations between the glasses share among neighbors and the signed
importance difference are Glasses No +0.13, Glasses Yes +0.27.
The correlations between the importance difference and the masking difference
are Glasses No +0.36, Glasses Yes +0.28.

The explanations refer to these labeled photos, the two occupation prompts,
the selected reference image and the approximate upper and lower rectangles.
Other facial and image features may contribute to the measured differences.
