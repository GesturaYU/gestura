# Models: the three recognizers (GES-88, GES-89, GES-92)

Each recognizer classifies a GES-87 window as push, slow wave, fast wave or no gesture. All three
have the same calls, so they can be compared on the same splits (GES-90).

| File | Recognizer | Needs |
|---|---|---|
| `threshold.py` | Threshold reference: three thresholds on CSI fluctuation (GES-88) | `requirements.txt` |
| `cnn.py` | Small 1D convolutional network trained from scratch (GES-89) | `requirements-models.txt` |
| `mantis.py` | Pre-trained time-series model Mantis-8M (GES-92) | `requirements-models.txt` and the weights |
| `fixed.py` | The fixed Sprint 5 settings of all three, and `make_recognizer` | |

## Use with the Sprint 5 settings

```python
from gestura.models.fixed import make_recognizer

rec = make_recognizer("cnn", train.rate_hz, seed=0)   # or "threshold"
rec.fit(train.X, train.class_label)                   # training session(s) only
labels = rec.predict(test.X)

rec = make_recognizer("mantis", train.rate_hz, mantis_weights="<folder of the weights>")
```

The settings are those of the Confluence page "Sprint 5 Fixed Model Settings". Use
`make_recognizer` rather than the classes: their defaults are not all the Sprint 5 settings (the
CNN trains 60 epochs by default, 40 in Sprint 5). Without validation sessions, leave `x_val` and
`y_val` out of `fit`; empty arrays are an error.

## Mantis: version, licence and adaptation

| | |
|---|---|
| Weights | `paris-noah/Mantis-8M` on Hugging Face, revision `bc7d5ab40c02133386a28e2c127f35c17c86901d` |
| SHA-256 of `model.safetensors` | `d5077b60438c477a627feeef0e7365588bdb351eaa5b5bcfb0b3d5fc5804f8c8`; `make_recognizer` refuses any other file |
| Licence of the weights | Apache-2.0 (model card) |
| Package | `mantis-tsfm` 1.1.0, Apache-2.0 (its LICENSE file; a metadata field in its code says MIT) |
| Adaptation in Sprint 5 | `frozen` mode, **no fine-tuning**: the encoder is not changed. The subcarriers are reduced to 8 channels with a PCA and a logistic regression (C = 10) is trained on the encoder output, both on the training windows only |

The `finetune` mode, which also trains the encoder, exists but is not used in Sprint 5. The code
downloads nothing; the weights stay outside the repository.
