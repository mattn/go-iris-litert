// Command go-iris-litert classifies iris flowers as setosa, versicolor or
// virginica from four measurements (sepal length, sepal width, petal length,
// petal width, in cm) with the trained .tflite model, run with LiteRT.
//
// With no arguments it samples random flowers from the dataset, classifies
// them, and compares each prediction with the class recorded in the CSV.
package main

import (
	"flag"
	"fmt"
	"log"
	"math/rand"
	"strconv"

	"github.com/mattn/go-litert"

	"github.com/mattn/go-iris-litert/iris"
)

func argmax(v []float32) int {
	best := 0
	for i, x := range v {
		if x > v[best] {
			best = i
		}
	}
	return best
}

func main() {
	modelPath := flag.String("model", "iris_model.tflite", "path to model file")
	all := flag.Bool("all", false, "print the probability of every species, not just the winner")
	dataPath := flag.String("data", "data/iris.csv", "dataset to sample from when no measurements are given")
	n := flag.Int("n", 10, "how many flowers to sample from the dataset")
	flag.Parse()
	if flag.NArg()%iris.Dim != 0 {
		log.Fatalf("measurements are in cm; give %d numbers per flower", iris.Dim)
	}

	var flowers [][iris.Dim]float32
	var want []int // class index from the CSV, nil when flowers came from the command line
	if flag.NArg() > 0 {
		args := flag.Args()
		flowers = make([][iris.Dim]float32, len(args)/iris.Dim)
		for i, arg := range args {
			v, err := strconv.ParseFloat(arg, 32)
			if err != nil {
				log.Fatalf("%s (%s): %v", arg, iris.Features[i%iris.Dim], err)
			}
			flowers[i/iris.Dim][i%iris.Dim] = float32(v)
		}
	} else {
		x, y, err := iris.Load(*dataPath)
		if err != nil {
			log.Fatal(err)
		}
		for _, i := range rand.Perm(len(x))[:min(*n, len(x))] {
			var f [iris.Dim]float32
			for j, v := range x[i] {
				f[j] = float32(v)
			}
			flowers = append(flowers, f)
			want = append(want, y[i])
		}
	}

	// Only errors: by default the runtime logs every accelerator it probes.
	env, err := litert.NewEnvironment(litert.WithMinLogSeverity(litert.LogError))
	if err != nil {
		log.Fatal(err)
	}
	defer env.Close()

	model, err := litert.NewModelFromFile(env, *modelPath)
	if err != nil {
		log.Fatal("cannot load model: ", err)
	}
	defer model.Close()

	// Run on the CPU through XNNPACK, LiteRT's default CPU kernels.
	options, err := litert.NewOptions()
	if err != nil {
		log.Fatal(err)
	}
	defer options.Close()
	if err := options.SetHardwareAccelerators(litert.AcceleratorCPU); err != nil {
		log.Fatal(err)
	}
	if err := options.SetCPUOptions(litert.CPUOptions{KernelMode: litert.CPUKernelModeDelegate}); err != nil {
		log.Fatal(err)
	}

	cm, err := litert.NewCompiledModel(env, model, options)
	if err != nil {
		log.Fatal("cannot compile model: ", err)
	}
	defer cm.Close()

	inputs, err := cm.CreateInputBuffers(0)
	if err != nil {
		log.Fatal(err)
	}
	outputs, err := cm.CreateOutputBuffers(0)
	if err != nil {
		log.Fatal(err)
	}

	correct := 0
	for k, f := range flowers {
		if err := litert.Write(inputs[0], f[:]); err != nil {
			log.Fatal(err)
		}
		if err := cm.Run(0, inputs, outputs); err != nil {
			log.Fatal("cannot run model: ", err)
		}
		p, err := litert.Read[float32](outputs[0])
		if err != nil {
			log.Fatal(err)
		}
		label := argmax(p)
		fmt.Printf("(%g, %g, %g, %g): %s (%.1f%%)",
			f[0], f[1], f[2], f[3], iris.Names[label], p[label]*100)
		if want != nil {
			if label == want[k] {
				correct++
				fmt.Printf(" ok")
			} else {
				fmt.Printf(" NG: dataset says %s", iris.Names[want[k]])
			}
		}
		fmt.Println()
		if *all {
			for i, name := range iris.Names {
				fmt.Printf("  %-10s %5.1f%%\n", name, p[i]*100)
			}
		}
	}
	if want != nil {
		fmt.Printf("%d/%d correct (%.1f%%)\n", correct, len(want), float64(correct)/float64(len(want))*100)
	}
}
