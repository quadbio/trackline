Trackline
==============================

A library for extracting features from tracking data, inferring hidden states via HMM and performing track clustering.
Code was tested on Mac operating systems Intel and Apple Silicon.

## Installation
Create and activate anaconda environment 

```bash
conda create --name trackline python=3.11
conda activate trackline
```
Git clone and install 

```bash
git clone https://github.com/quadbio/trackline.git
cd trackline
pip install .
```
For reference, all required dependencies can be found in the trackline.yml file. Installation should run within a few minutes.

## Demo

The folder "demo" contains a .csv file with example tracking data that was used to demo the code. Required jupyter notebooks and expected output tables are provided as well. Notebooks need to be run in the given order, further instructions and directions to necessary input and output files can be found within the notebooks.
Demo should run on the order of minutes using the provided models for Hidden Markov Modelling.

--------

<p><small>Project based on the <a target="_blank" href="https://drivendata.github.io/cookiecutter-data-science/">cookiecutter data science project template</a>. #cookiecutterdatascience</small></p>
