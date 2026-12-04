### `DenseAutoencoder`: it seems like it still has overfitting and the PR_AUC swings wildly



### `TopKSparseAutoencoder`: it works better than dense AE
*    * it worked better with `prepare_dataloaders(initial_scalling=True)`

    *First run: Epoch 001 | Train MSE: 0.050773 | Val MSE (0): 0.000725 | Val MSE (1): 0.001259 | This may seem a little bit of
    because the Train MSE > Val MSE (~50 times) but probably the first few batches start from random weights with huge error.
    By the end of Epoch 1, Adam has already driven the error down,which is why Val MSE (0) (measured after Epoch 1 finishes) is already 0.000725
    The next epochs seem normal:
    Epoch 002 | Train MSE: 0.000651 | Val MSE (0): 0.000708 | Val MSE (1): 0.001240 | Val ROC-AUC: 0.8679 | Val PR-AUC: 0.4617 | Val BAC: 0.7849
    Epoch 003 | Train MSE: 0.000649 | Val MSE (0): 0.000729 | Val MSE (1): 0.001278 | Val ROC-AUC: 0.8727 | Val PR-AUC: 0.4779 | Val BAC: 0.7884
    Epoch 004 | Train MSE: 0.000648 | Val MSE (0): 0.000674 | Val MSE (1): 0.001282 | Val ROC-AUC: 0.9104 | Val PR-AUC: 0.6001 | Val BAC: 0.8246

*   For `epoch 2-8`, the `Train MSE barely` moves `0.000651 → 0.000610` 
*   From epoch `12 to 20(final)` the  `Val MSE (1)` keep decreasing so probably the model has too many hiddens units or the 
    `k=8` is too large and the model learns to reconstruct anomalies too 

*    * There is a `large decrease in PR-AUC in the last 2 epochs` which seems wrong:

    Epoch 018 | Train MSE: 0.000225 | Val MSE (0): 0.000159 | Val MSE (1): 0.000534 | Val ROC-AUC: 0.9814 | `Val PR-AUC: 0.8206`| Val BAC: 0.9476
    Epoch 019 | Train MSE: 0.000217 | Val MSE (0): 0.000191 | Val MSE (1): 0.000410 | Val ROC-AUC: 0.8853 | `Val PR-AUC: 0.4707`| Val BAC: 0.8122
    Epoch 020 | Train MSE: 0.000213 | Val MSE (0): 0.000156 | Val MSE (1): 0.000376 | Val ROC-AUC: 0.9074 | `Val PR-AUC: 0.5078`| Val BAC: 0.8324

    2nd run `k=6`: almost the same problems as before.

    3th run `k=4`: almost the same problems but the metrics look better.

    4th run `k=2`: this gave me the clearest threshold between class 0/1.The results are the best so far.
    The results also seem okay: - the  `Val MSE (1): 0.001246` `Val MSE (1): 0.001083` `Val MSE (1): 0.001375 ` stays in that interval
                                while the `Train MSE` and `Val MSE` keep decreasing monotonically.
                                - the `VAL BAC` seems to increase monotonically
                                -the `VAL ROC-AUC` seems healthy
                                -`Val PR-AUC` swings but at the beginning and then doesn't swing so wildly
                                [Test Results - Grid-Search Optimal Threshold (0.000923)]
    `Precision: 0.7390 | Recall: 0.9496 | F1: 0.8312`
    `ROC-AUC:   0.9905 | PR-AUC: 0.9320`
    `| BAC: 0.9559`
    Confusion Matrix:
    [[2887  113]
    [  17  320]]
    Because the same 2 activations fired for each input,I will test a DenseAE with only one hidden layer of size 2

    It is also good with weight_decay=0 but it needs more patience(15) for EarlyStopping to not finish before it converges at the minimum

    `Precision: 0.7146 | Recall: 0.9585 | F1: 0.8188`
    `ROC-AUC:   0.9914 | PR-AUC: 0.9414`
    `| BAC: 0.9577`
     Confusion Matrix:
    [[2871  129]
    [  14  323]]

### TopKSparseAutoencoder2
   ### One of the best so far (F1 for threshold tuning and weight_decay=1e-4)
   [Test Results - Grid-Search Optimal Threshold (0.001008)]
    `Precision: 0.8592 | Recall: 0.9050 | F1: 0.8815`
    `ROC-AUC:   0.9920 | PR-AUC: 0.9388`
    `| BAC: 0.9442`
    Confusion Matrix:
    [[2950   50]
    [  32  305]]

    Also the reconstruction error clearly discriminate between 0/1
    Because the model uses the same 2 activations for every X, I will use 

### CenteredUnitNormAE
    One of the best,almost the same metrics as the above( weight_decay=1e-4,Adam)
    Also has stability for msl=1000.For msl=995 it swings between epochs(maybe not enough data or the 0(msl=994)/1(msl=995) classes are too similar )

    Also it have good results with (AdamW and weight_decay=0.6)

### DenseAE2: it is very close to TopKSAE(k=2) in what concerns the metrics

### KLSparseAutoencoder
[Best Config by Val PR-AUC]: {'hidden_dims': (512,), 'rho': 0.03, 'beta': 0.05, 'lr': 0.001, 'weight_decay': 0.0001}
[Test Results - Grid-Search Optimal Threshold (0.001084)]
    `Precision: 0.8115 | Recall: 0.9199 | F1: 0.8623`
    `ROC-AUC:   0.9874 | PR-AUC: 0.9039`
    `| BAC: 0.9479`
    Confusion Matrix:
    [[2928   72]
    [  27  310]]
But the PR-AUC swings


### Mahalanobis vs MSE
    Mahalanobis seems to hurt the performance.
    I read somewere that it works if Features have different scales or are correlated(Alex said something that they are as little corelated as possible if I well recall, also they doesn't seem to be on different scales)

### Other reconstruction metrics
    I've tested other reconstruction distances and `Top-32 MSE` won, thought it is almost identical to simple `MSE`
    This was conducted on window_size=1

### The difference between embeddings
    The window_size=1 performs better than window_size=2


