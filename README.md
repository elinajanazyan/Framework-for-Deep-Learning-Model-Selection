## A Mathematical Framework for Deep Learning Model Selection Under Resource Constraints

This project studies the trade-off between predictive accuracy and computational resources for convolutional neural networks, with a focus on VGG-style models and MobileNet architectures.

## Project Structure
- src/ — model definitions, training, and evaluation scripts  
- data/ — MNIST dataset files  
- experiments/ — recorded metrics and results  
- report/ — LaTeX report and figures

## Overview
Models are trained on handwritten digit classification and analyzed by fitting accuracy as a function of a chosen resource variable. The resulting curves are used to study Pareto-optimal model choices under resource constraints.

## Usage
Run the training and evaluation scripts from the `src/` directory. Figures used in the report are generated and saved in `report/figures/`.
