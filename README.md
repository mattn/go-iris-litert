# go-iris-litert

Classify iris flowers as setosa, versicolor or virginica from four
measurements with a neural network, in Go only.

A sibling project of
[go-kani-litert](https://github.com/mattn/go-kani-litert) and
[go-fizzbuzz-litert](https://github.com/mattn/go-fizzbuzz-litert): the model
is trained in pure Go with a hand-written backprop/Adam implementation — no
Python and no TensorFlow — and the `.tflite` flatbuffer is generated directly
from Go, then run with [go-litert](https://github.com/mattn/go-litert)
(LiteRT, the successor of TensorFlow Lite) on the CPU (XNNPACK) without cgo.

This is the LiteRT port of
[go-iris-tflite](https://github.com/mattn/go-iris-tflite), which used the
old TFLite interpreter API through cgo.

## How it works

1. `cmd/train` trains dense(4→8) tanh, dense(8→3) softmax — 67 parameters —
   on Fisher's 150 flowers ([`data/`](data/ATTRIBUTION.md)). Features are
   standardized for training and the standardization is folded back into the
   first layer's weights, so the saved model takes raw centimeters. Accuracy
   is reported with stratified 5-fold cross-validation (97.3%), then the
   final model is fit on all 150 flowers and written as `iris_model.tflite`.
2. The command takes four measurements per flower — sepal length, sepal
   width, petal length, petal width, in cm — and runs them through the model
   with go-litert.

## Usage

Requires the LiteRT runtime library `libLiteRt.so` at run time (see
[go-litert](https://github.com/mattn/go-litert#installation) for how to
install it). No C compiler is needed: everything builds with
`CGO_ENABLED=0`.

```
$ go run ./cmd/train      # optional: iris_model.tflite is checked in
$ go run . -all 5.1 3.5 1.4 0.2 6.4 3.2 4.5 1.5 7.7 3.8 6.7 2.2
(5.1, 3.5, 1.4, 0.2): setosa (99.8%)
  setosa      99.8%
  versicolor   0.2%
  virginica    0.0%
(6.4, 3.2, 4.5, 1.5): versicolor (99.2%)
  setosa       0.1%
  versicolor  99.2%
  virginica    0.8%
(7.7, 3.8, 6.7, 2.2): virginica (99.7%)
  setosa       0.0%
  versicolor   0.3%
  virginica   99.7%
```

Give any multiple of four numbers; each group of four is one flower. Omit
`-all` to print only the winning species.

With no measurements it samples random flowers from `data/iris.csv` and
checks each prediction against the class recorded in the CSV:

```
$ go run . -n 5
(5.2, 3.4, 1.4, 0.2): setosa (99.8%) ok
(6.1, 3, 4.6, 1.4): versicolor (98.9%) ok
(5.6, 2.8, 4.9, 2): virginica (98.5%) ok
(4.9, 2.4, 3.3, 1): versicolor (98.6%) ok
(6.9, 3.2, 5.7, 2.3): virginica (99.8%) ok
5/5 correct (100.0%)
```

`-n` picks the sample size (default 10; `-n 150` scores the whole dataset)
and `-data` points at a different CSV.

## License

MIT

## Author

Yasuhiro Matsumoto (a.k.a. mattn)
