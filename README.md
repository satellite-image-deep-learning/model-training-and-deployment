<div align="center">
  <p>
    <a href="https://www.satellite-image-deep-learning.com/">
        <img src="logo.png" width="700">
    </a>
</p>
  <h2>Training and deployment of deep learning models applied to satellite and aerial imagery.</h2>

# 👉 [satellite-image-deep-learning.com](https://www.satellite-image-deep-learning.com/) 👈

</div>

**[Practical usability](USABILITY.md)** · 🟢 Documented open-source workflow · 🟡 Setup, access or licensing caveat · 🔴 Confirmed blocker

An LLM reviewed documentation and source code without running workloads. Background reading is unmarked. See the [assessments and sources](USABILITY.csv) or [contribute a resource](CONTRIBUTING.md).

## Contents

* [Training](#training)
* [Large images and streaming](#large-images-and-streaming)
* [Evaluation](#evaluation)
* [Hosted notebooks and GPUs](#hosted-notebooks-and-gpus)
* [Model deployment](#model-deployment)
* [Serving and optimisation](#serving-and-optimisation)
* [Tracking and monitoring](#tracking-and-monitoring)
* [AWS](#aws)
* [AWS serverless inference](#aws-serverless-inference)
* [AWS infrastructure and orchestration](#aws-infrastructure-and-orchestration)
* [AWS examples](#aws-examples)
* [Google Cloud](#google-cloud)
* [Microsoft Azure](#microsoft-azure)
* [Web apps](#web-apps)
* [Onboard inference](#onboard-inference)

## Training

Start with a small baseline. Split scenes by location and acquisition date before tiling so overlapping chips stay together. Fit normalisation on the training split and apply the same transform to validation, test and inference inputs. For multispectral images, record band order, scaling and no-data handling.

Apply random augmentation to training samples and transform masks and boxes consistently. Keep validation repeatable. Tune the learning rate and batch size together, and decide which layers to fine-tune using held-out results. Record split IDs, seeds, environment, configuration and checkpoint selection.

* 🟢 [JAX](https://github.com/google/jax) → Compile and differentiate numerical functions.
* 🟢 [Julia](https://julialang.org/) → Run numerical experiments locally.
* 🟢 [Kornia](https://github.com/kornia/kornia) → Apply differentiable vision transforms to tensors.
* 🟢 [TensorFlow Embedding Projector](https://projector.tensorflow.org/) → Explore embeddings in the browser.
* 🟡 [Choosing the number of clusters](https://medium.com/@tobyzawthuhtet/finding-an-optimal-number-of-k-classes-for-unsupervised-classification-on-remote-sensing-data-35a5faa0a608) → Use the elbow method on remote sensing data. · *Input preparation needs checking.*
* 🟡 [Fully convolutional classification](https://learnopencv.com/fully-convolutional-image-classification-on-arbitrary-sized-image/) → Adapt a PyTorch classifier to different image sizes. · *Torchvision compatibility needs checking.*
* 🟡 [Geolocation features](https://towardsdatascience.com/leveraging-geolocation-data-for-machine-learning-essential-techniques-192ce3a969bc) → Engineer spatial predictors from addresses and coordinates. · *Check geocoding access requirements.*
* 🟡 [Gradio and Weights & Biases](https://wandb.ai/abidlabs/your-test-project/reports/How-Gradio-and-W-B-Work-Beautifully-Together---Vmlldzo4MTk0MzI) → Monitor predictions during training. · *Hosted tracking requires an account.*
* 🟡 [Multiband PyTorch data loader](https://medium.com/analytics-vidhya/how-to-create-a-custom-dataset-loader-in-pytorch-from-scratch-for-multi-band-satellite-images-c5924e908edf) → Write a custom Dataset for satellite imagery. · *Full tutorial requires membership.*
* 🟡 [Multispectral augmentation](https://towardsdatascience.com/how-to-implement-augmentations-for-multispectral-satellite-images-segmentation-using-fastai-v2-and-ea3965736d1) → Transform images and masks using fastai and Albumentations. · *Library versions need checking.*
* 🟡 [Multispectral DataBlock](https://towardsdatascience.com/how-to-create-a-datablock-for-multispectral-satellite-image-segmentation-with-the-fastai-v2-bc5e82f4eb5) → Build a fastai segmentation data pipeline. · *Full tutorial requires membership.*
* 🟡 [RGB to multichannel transfer learning](https://towardsdatascience.com/implementing-transfer-learning-from-rgb-to-multi-channel-imagery-f87924679166) → Adapt pretrained layers for additional bands. · *Backbone compatibility needs checking.*
* 🟡 [satellite-segmentation-pytorch](https://github.com/obravo7/satellite-segmentation-pytorch) → Train a U-Net and generate segmentation labels. · *No clear software licence.*
* 🟡 [SSD anchor ratios](https://github.com/tensorflow/models/blob/master/research/object_detection/colab_tutorials/generate_ssd_anchor_box_aspect_ratios_using_k_means_clustering.ipynb) → Cluster XML annotations to generate a TensorFlow detector configuration. · *TensorFlow environment is unpinned.*
* 🟡 [TensorBoard embedding visualisation](https://medium.com/gsi-technology/visualising-embeddings-using-t-sne-8fd4e31b56e2) → Inspect embeddings with t-SNE. · *Full tutorial requires membership.*
* 🟡 [Transfer learning on greyscale images](https://towardsdatascience.com/transfer-learning-on-greyscale-images-how-to-fine-tune-pretrained-models-on-black-and-white-9a5150755c7a) → Adapt pretrained networks to one input channel. · *Example environment is unspecified.*
* [A recipe for training neural networks](http://karpathy.github.io/2019/04/25/recipe/) → Practical advice on baselines, debugging and overfitting.
* [Building a satellite imagery dataset](https://omdena.com/blog/satellite-imagery-dataset/) → A checklist for collecting imagery and labels.
* [Choosing a loss function](https://medium.com/earthcube-stories/techsecret-how-to-use-deep-learning-on-satellite-imagery-episode-1-playing-with-the-loss-8fc05c90a63a) → Experiments with segmentation objectives on satellite images.
* [Data handling for imagery](https://medium.com/picterra/on-the-importance-of-proper-data-handling-part-1-b78e4bfd9a7c) → Why data preparation affects model quality.
* [Dataset design and labelling](https://medium.com/the-downlinq/setting-a-foundation-for-machine-learning-datasets-and-labeling-9733ec48a592) → The role of negative examples in training data.
* [Development Seed ML tooling in 2022](https://developmentseed.org/blog/2022-09-27-ml-tooling) → Historical survey of tooling choices. Only the site shell was accessible.
* [Ensembling aerial detectors](https://medium.com/earthcube-stories/boosting-object-detection-performance-through-ensembling-on-satellite-imagery-949e891dfb28) → Discussion of combining predictions from several detectors.
* [GAN augmentation for satellite imagery](https://geoawesome.com/introduction-to-satellite-image-augmentation-with-generative-adversarial-networks/) → Video introduction to generating additional training imagery.
* [Getting started with satellite analysis](https://medium.com/futuring-peace/how-to-change-the-world-from-space-d4186e76da43) → Ten suggestions for planning an imagery project.
* [How not to test a model](https://medium.com/earthcube-stories/how-not-to-test-your-deep-learning-algorithm-c435993f873b) → Common evaluation errors and sources of leakage.
* [Image augmentations for aerial datasets](https://blog.roboflow.com/image-augmentations-for-aerial-datasets/) → How image orientation and scale affect augmentation choices.
* [Machine learning acronyms](https://github.com/AgaMiko/machine-learning-acronyms) → Glossary of terminology used in training and evaluation.
* [Normalising satellite images](https://medium.com/sentinel-hub/how-to-normalize-satellite-images-for-deep-learning-d5b668c885af) → Comparison of scaling and percentile strategies.
* [Object or pixel evaluation](https://elisecolin.medium.com/how-to-evaluate-detection-performance-with-object-or-pixel-approaches-bcc3181c3379) → How evaluation units affect detection results.
* [Remote sensing infrastructure](https://medium.com/earthcube-stories/ai-products-and-remote-sensing-yes-it-is-hard-and-yes-you-need-a-good-infra-4b5d6cf822f1) → An engineering case study on managing imagery and labels.
* [Resolution and classification accuracy](https://medium.com/the-downlinq/quantifying-the-effects-of-resolution-on-image-classification-accuracy-7d657aca7701) → Experiments on the relationship between spatial resolution and performance.
* [SpaceNet 4 off-nadir challenges](https://medium.com/the-downlinq/challenges-with-spacenet-4-off-nadir-satellite-imagery-look-angle-and-target-azimuth-angle-2402bc4c3cf6) → How look angle and azimuth affect detection.
* [YOLOv5 image size discussion](https://github.com/ultralytics/yolov5/issues/3306) → Discussion of training resolution and dataset size.

## Large images and streaming

For images that exceed memory, read windows from a cloud-optimised GeoTIFF (COG). Use overlap to reduce edge artefacts, merge duplicate detections and preserve the raster transform when stitching predictions. STAC catalogues help locate scenes and their assets.

* 🟢 [LitData](https://github.com/Lightning-AI/litData) → Stream local training samples in PyTorch.
* 🟢 [Rumi](https://github.com/asterisk-labs/rumi) → Read raster windows from compressed datacubes.
* 🟢 [SAHI](https://github.com/obss/sahi) → Run sliced inference on large images.
* 🟡 [PyTorch cloud GeoTIFF optimisation](https://github.com/microsoft/pytorch-cloud-geotiff-optimization) → Benchmark streaming and train on optimised rasters. · *Training datasets require passwords.*

## Evaluation

Report the evaluation unit, split and threshold. With rare targets, include precision and recall alongside accuracy. For segmentation, specify how no-data pixels and empty classes affect intersection over union. For detection, state the matching threshold and average precision convention.

For a binary decision, precision is TP / (TP + FP), recall is TP / (TP + FN) and the false positive rate is FP / (FP + TN). F1 is the harmonic mean of precision and recall. State how you handle zero denominators.

* 🟢 [olmoearth_inferenceX](https://github.com/2imi9/olmoearth_inferenceX) → Evaluate Earth observation maps with reference samples.
* 🟢 [PaPPI](https://github.com/microsoft/PaPPI) → Estimate uncertainty with prediction-powered inference.
* 🟡 [Object Detection Metrics](https://github.com/rafaelpadilla/Object-Detection-Metrics) → Calculate Pascal VOC metrics from prediction files. · *Legacy Qt dependencies need checking.*
* [Accuracy and precision](https://en.wikipedia.org/wiki/Accuracy_and_precision#In_binary_classification) → Definitions for binary classification.
* [Beyond classification accuracy](https://machinelearningmastery.com/classification-accuracy-is-not-enough-more-performance-measures-you-can-use/) → How class balance changes the interpretation of performance measures.
* [ROC and AUC](https://developers.google.com/machine-learning/crash-course/classification/roc-and-auc) → How decision thresholds change true and false positive rates.

## Hosted notebooks and GPUs

Small experiments can run on CPU. For larger runs, check accelerator availability, quotas and costs before choosing Colab, Kaggle or another provider. Save checkpoints outside the runtime and follow the provider’s usage limits. Session length and hardware can change.

* 🟡 [Google Colab](https://colab.research.google.com) → Run notebooks on managed hardware. · *Accelerator availability varies by account.*
* 🟡 [Lightning AI](https://lightning.ai/) → Run training jobs in hosted environments. · *Hosted compute requires an account.*
* 🟡 [SageMaker Studio Lab](https://studiolab.sagemaker.aws/) → Run hosted Jupyter notebooks. · *Studio Lab account approval required.*
* [Colab paid plans](https://colab.research.google.com/signup) → Pricing and plan information for managed notebooks.
* [Practical Deep Learning for Coders](https://course19.fast.ai) → Historical fast.ai course from 2019. Provider availability and notebook setup may have changed.

## Model deployment

Test a known input against the local model before wrapping it in an HTTP or gRPC service. Record expected band order, shape, units, coordinate system and response format. Compare deployed predictions with the local result and measure latency on representative scenes.

* 🟢 [Anaximander](https://github.com/microsoft/nxmndr) → Serve geospatial inference over gRPC.
* 🟢 [NI4OS-RSSC](https://github.com/risojevicv/NI4OS-RSSC) → Classify remote sensing scenes with a web service.
* 🟡 [Airbus ship detection](https://github.com/jancervenka/airbus-ship-detection) → Train a detector or serve a Keras model. · *Supply or train the checkpoint.*
* 🟡 [Async PyTorch gRPC serving](https://github.com/FrancescoSaverioZuppichini/deploy-models-with-grpc-pytorch-asyncio) → Send an example image to a ResNet service. · *Example targets Python 3.9.*
* 🟡 [BMW YOLOv4 training automation](https://github.com/BMW-InnovationLab/BMW-YOLOv4-Training-Automation) → Build a Darknet container for detection. · *Check legacy Darknet build dependencies.*
* 🟡 [clearcut_detection](https://github.com/QuantuMobileSoftware/clearcut_detection) → Serve forest clearing predictions with Django. · *Request weights from the maintainers.*
* 🟡 [FastAPI TensorFlow backend](https://github.com/SoySauceNZ/backend) → Serve crash severity predictions with FastAPI. · *Train the missing model separately.*
* 🟡 [FTW inference API](https://github.com/fieldsoftheworld/ftw-inference-api) → Predict field boundaries and return GeoJSON. · *Package and repository licences disagree.*
* 🟡 [Geospatial web service](https://hatarilabs.com/ih-en/how-to-make-a-geospatial-rest-api-web-service-with-python-flask-and-shapely-tutorial) → Expose geospatial data through a Python API. · *Dependency versions are unspecified.*
* 🟡 [Keras REST API walkthrough](https://blog.keras.io/building-a-simple-keras-deep-learning-rest-api.html) → Wrap image classification in a Flask endpoint. · *Legacy Keras APIs need updating.*
* 🟡 [openEO Geospatial AI Playbook](https://github.com/Open-EO/openeo-python-client/blob/master/docs/cookbook/geospatial-ai-playbook.md) → Train, package and validate a geospatial model. · *Requires access to an openEO backend.*
* 🟡 [Sat2Graph inference server](https://github.com/songtaohe/Sat2Graph/tree/master/docker) → Extract road graphs from aerial tiles. · *Container restricted to academic use.*
* 🟡 [Scaling a Keras REST API](https://www.pyimagesearch.com/2018/01/29/scalable-keras-deep-learning-rest-api/) → Queue prediction requests using Redis. · *Legacy serving dependencies need checking.*
* 🟡 [simple-keras-rest-api](https://github.com/jrosebr1/simple-keras-rest-api) → Send an image to a local Flask predictor. · *Keras and TensorFlow versions unspecified.*
* [Detection on terabyte-scale imagery](https://github.com/orhannurkan/API-algorithm-for-terabyte-size-images-) → Illustrated algorithm for splitting and combining predictions. The author explicitly withholds the company implementation.

## Serving and optimisation

Check operator support before converting or quantising a model. Compare accuracy, memory use and latency on the target hardware. Browser deployments also need a strategy for model downloads and cache updates.

* 🟢 [gdal-unet](https://github.com/isaaccorley/gdal-unet) → Run a U-Net on a raster using GDAL.
* 🟢 [Hummingbird](https://github.com/microsoft/hummingbird) → Compile a fitted tree model into tensor operations.
* 🟢 [LitServe](https://github.com/Lightning-AI/LitServe) → Serve a Python model with request batching.
* 🟢 [ONNX Runtime](https://onnxruntime.ai/docs/) → Run an exported model locally on CPU.
* 🟢 [TensorFlow Serving](https://github.com/tensorflow/serving) → Serve a SavedModel over HTTP.
* 🟡 [NVIDIA TAO object detection](https://developer.nvidia.com/blog/preparing-models-for-object-detection-with-real-and-synthetic-data-and-tao-toolkit/) → Fine-tune a detector with real and synthetic imagery. · *Requires NVIDIA tooling and hardware.*
* 🟡 [RedisAI](https://github.com/RedisAI/RedisAI) → Execute inference through a Redis module. · *Unmaintained with restrictive licensing.*
* 🟡 [SageMaker inference toolkit](https://github.com/aws/sagemaker-inference-toolkit) → Package a model for a SageMaker container. · *Archived toolkit requires compatibility checks.*
* 🟡 [TensorRT_Inference](https://github.com/lzh420202/TensorRT_Inference) → Run oriented object detection on Jetson. · *Requires a legacy JetPack environment.*
* 🟡 [TorchServe](https://github.com/pytorch/serve) → Serve archived PyTorch models. · *No further security patches planned.*
* 🟡 [Triton Inference Server](https://github.com/triton-inference-server/server) → Serve models from a local model repository. · *Quick start requires compatible NVIDIA hardware.*
* [TensorFlow.js satellite classification](https://www.youtube.com/watch?v=9zqjgeqc-ew) → Video demonstration of browser-based inference.

## Tracking and monitoring

Version the data, code and model together. Track failed requests, input drift and performance on newly labelled scenes. Keep a tested rollback path.

* 🟢 [Deepchecks](https://github.com/deepchecks/deepchecks) → Validate datasets and models locally.
* 🟢 [DVC](https://dvc.org/) → Version local training data and pipeline stages.
* 🟢 [fAIr-models](https://github.com/hotosm/fAIr-models) → Register, fine-tune and serve models locally.
* 🟢 [whylogs](https://github.com/whylabs/whylogs) → Profile data locally before and after deployment.
* 🟡 [Flask and WhyLabs monitoring](https://towardsdatascience.com/deploy-and-monitor-your-ml-application-with-flask-and-whylabs-4cd1e757c94b) → Monitor a deployed prediction service. · *Hosted integration needs checking.*
* 🟡 [GitHub Actions for MLOps](https://web.archive.org/web/20231202174932/https://neptune.ai/blog/build-mlops-pipelines-with-github-actions-guide) → Automate a training pipeline. · *Archived integration examples need updating.*
* 🟡 [Weights & Biases](https://wandb.ai/) → Track experiments in a hosted workspace. · *Hosted dashboard requires an account.*
* [Geospatial model catalogue](https://github.com/radiantearth/geo-ml-model-catalog) → Historical specification. Its maintainers moved development to the STAC ML Model Extension.
* [MLOps overview](https://en.wikipedia.org/wiki/MLOps) → Definitions and lifecycle concepts.
* [Model performance monitoring](https://web.archive.org/web/20251006161102/https://neptune.ai/blog/ml-model-performance-monitoring) → Archived discussion of operational and prediction quality metrics.

## AWS

Check regional availability, IAM permissions, storage, data transfer and idle endpoint costs. Set a budget and remove resources after testing.

* 🟡 [Amazon OpenSearch Service](https://aws.amazon.com/opensearch-service/) → Host a searchable image index. · *Requires AWS search infrastructure.*
* 🟡 [Amazon S3](https://aws.amazon.com/s3/) → Store training images and model outputs. · *Requires AWS storage permissions.*
* 🟡 [Amazon SageMaker](https://aws.amazon.com/sagemaker/) → Manage training jobs and inference endpoints. · *Requires AWS compute access.*
* 🟡 [Amazon WorkSpaces Applications](https://aws.amazon.com/appstream2/) → Stream a desktop application to remote users. · *Requires managed streaming capacity.*
* 🟡 [Asynchronous video inference](https://aws.amazon.com/blogs/machine-learning/run-computer-vision-inference-on-large-videos-with-amazon-sagemaker-asynchronous-endpoints/) → Run long video jobs on a SageMaker endpoint. · *Requires SageMaker and S3 access.*
* 🟡 [Athena](https://aws.amazon.com/athena/) → Query files stored in S3. · *Requires AWS query permissions.*
* 🟡 [AWS App Runner](https://aws.amazon.com/blogs/containers/introducing-aws-app-runner/) → Maintain an existing container deployment. · *Existing AWS App Runner customers only.*
* 🟡 [AWS Batch](https://aws.amazon.com/batch/) → Schedule containerised training jobs. · *Requires AWS compute permissions.*
* 🟡 [AWS Inferentia](https://aws.amazon.com/machine-learning/inferentia/) → Deploy a compiled model on inference accelerators. · *Needs compatible AWS accelerator instances.*
* 🟡 [Deep Learning AMIs](https://aws.amazon.com/machine-learning/amis/) → Start an EC2 machine with ML dependencies. · *Requires EC2 access and billing.*
* 🟡 [Deep learning on AWS Batch](https://aws.amazon.com/blogs/compute/deep-learning-on-aws-batch/) → Submit a training job to a GPU queue. · *Requires AWS provisioning and GPU quota.*
* 🟡 [GAN training on SageMaker](https://aws.amazon.com/blogs/machine-learning/build-gan-with-pytorch-and-amazon-sagemaker/) → Train a PyTorch generator in a managed job. · *Requires AWS and compatible training images.*
* 🟡 [Keras notebook setup on EC2](https://blog.keras.io/running-jupyter-notebooks-on-gpu-on-aws-a-starter-guide.html) → Configure a GPU notebook server. · *Legacy EC2 setup needs updating.*
* 🟡 [RDS for PostgreSQL](https://aws.amazon.com/rds/postgresql/) → Host imagery metadata in a relational database. · *Requires a managed database.*
* 🟡 [Redshift](https://aws.amazon.com/redshift/) → Query imagery metadata in a data warehouse. · *Requires AWS warehouse access.*
* 🟡 [Rekognition Custom Labels](https://aws.amazon.com/rekognition/custom-labels-features/) → Train a managed image classifier or detector. · *Requires AWS access and billing.*
* 🟡 [Sentinel-2 with Rekognition](https://ryfeus.medium.com/training-models-using-satellite-imagery-on-amazon-rekognition-custom-labels-dd44ac6a3812) → Train a satellite classifier with Custom Labels. · *Requires Rekognition project access.*
* 🟡 [SpaceNet 6 baseline](https://medium.com/the-downlinq/deploying-the-spacenet-6-baseline-on-aws-c811ad82da1) → Train on radar and optical imagery in AWS. · *Requires AWS compute and challenge data.*
* [Comparing cloud vision services](https://blog.roboflow.com/automl-vs-rekognition-vs-custom-vision/) → Historical comparison of AutoML, Rekognition and Custom Vision.
* [Redshift and PostgreSQL differences](https://docs.aws.amazon.com/redshift/latest/dg/c_redshift-and-postgres-sql.html) → Compatibility notes for porting SQL queries.
* [S3 plugin for PyTorch](https://aws.amazon.com/blogs/machine-learning/announcing-the-amazon-s3-plugin-for-pytorch/) → Historical announcement of the original plugin. Check current tooling before adopting its interface.
* [SageMaker launch preview](https://aws.amazon.com/blogs/aws/preview-use-amazon-sagemaker-to-build-train-and-deploy-ml-models-using-geospatial-data/) → Historical preview of managed training and deployment. Interfaces have since changed.

### AWS serverless inference

Measure startup time and memory with the actual model. For long-running jobs, consider asynchronous processing or batch workers.

* 🟡 [AWS Lambda](https://aws.amazon.com/lambda/) → Run event-driven inference. · *Requires AWS deployment permissions.*
* 🟡 [AWS SAM](https://docs.aws.amazon.com/serverless-application-model/index.html) → Deploy a serverless stack from a template. · *Deployment requires AWS credentials.*
* 🟡 [DagsHub, MLflow and Lambda](https://towardsdatascience.com/how-to-deploy-your-ml-model-using-dagshub-mlflow-aws-lambda-c85e07b06ef6) → Deploy a tracked model to a serverless function. · *Requires membership and cloud credentials.*
* 🟡 [Lambda container samples](https://github.com/aws-samples/aws-lambda-docker-serverless-inference) → Serve a model from a container image. · *Requires AWS deployment permissions.*
* 🟡 [PyTorch on AWS Lambda](https://aws.amazon.com/blogs/machine-learning/using-container-images-to-run-pytorch-models-in-aws-lambda/) → Package inference in a Lambda container. · *Requires AWS deployment permissions.*
* 🟡 [SageMaker Serverless Inference](https://docs.aws.amazon.com/sagemaker/latest/dg/serverless-endpoints.html) → Deploy a managed serverless endpoint. · *Requires AWS access and billing.*
* 🟡 [SageMaker with API Gateway](https://github.com/philschmid/cdk-samples/tree/master/sagemaker-serverless-huggingface-endpoint) → Deploy a Hugging Face model with CDK. · *Requires AWS and legacy CDK checks.*
* 🟡 [Serverless satellite processing](https://aws.amazon.com/blogs/compute/processing-satellite-imagery-with-serverless-architecture/) → Split and process large images using queued functions. · *Requires AWS infrastructure and permissions.*

### AWS infrastructure and orchestration

* 🟡 [Amazon MWAA examples](https://github.com/aws-samples/amazon-mwaa-examples) → Run example DAGs on managed Airflow. · *Requires managed Airflow access.*
* 🟡 [Automated COG conversion](https://aws.amazon.com/blogs/storage/automatically-convert-satellite-imagery-to-cloud-optimized-geotiffs-for-hosting-in-amazon-s3/) → Convert new imagery to cloud-optimised GeoTIFFs. · *Requires AWS deployment permissions.*
* 🟡 [AWS CDK](https://aws.amazon.com/cdk/) → Define cloud resources in application code. · *Requires AWS deployment access.*
* 🟡 [AWS GDAL Robot](https://github.com/mblackgeo/aws-gdal-robot) → Convert uploaded TIFFs using Lambda and Batch. · *AWS setup and licensing need checking.*
* 🟡 [AWS Glue](https://aws.amazon.com/glue) → Prepare data through managed ETL jobs. · *Requires AWS data permissions.*
* 🟡 [AWS SDK for pandas](https://github.com/awslabs/aws-data-wrangler) → Read and write tabular data on AWS. · *Requires access to AWS data.*
* 🟡 [Boto3](https://boto3.amazonaws.com/v1/documentation/api/latest/index.html) → Use Python to control AWS resources. · *AWS operations require credentials.*
* 🟡 [Managed Workflows for Apache Airflow](https://aws.amazon.com/managed-workflows-for-apache-airflow/) → Schedule and monitor DAGs. · *Requires a provisioned AWS environment.*
* 🟡 [SageMaker SSH helper](https://github.com/aws-samples/sagemaker-ssh-helper) → Connect to managed training and inference resources. · *Requires IAM and Systems Manager permissions.*
* 🟡 [Step Functions](https://aws.amazon.com/step-functions/) → Coordinate multi-stage inference jobs. · *Requires AWS workflow permissions.*
* 🟡 [Step Functions Data Science SDK](https://github.com/aws/aws-step-functions-data-science-sdk-python) → Define AWS workflows in Python. · *Execution requires AWS credentials.*
* 🟡 [Terraform](https://www.terraform.io/) → Provision repeatable cloud infrastructure. · *Cloud deployment requires provider credentials.*
* 🟡 [terraform-aws-tile-service](https://github.com/addresscloud/terraform-aws-tile-service) → Deploy a raster and vector tile service. · *Requires AWS deployment permissions.*
* 🟡 [Workflow Studio](https://aws.amazon.com/blogs/aws/new-aws-step-functions-workflow-studio-a-low-code-visual-tool-for-building-state-machines/) → Design a state machine visually. · *Requires AWS console access.*
* 🟡 [XGBoost pipelines with Airflow](https://aws.amazon.com/blogs/machine-learning/orchestrate-xgboost-ml-pipelines-with-amazon-managed-workflows-for-apache-airflow/) → Orchestrate managed training jobs. · *Requires Airflow and AWS compute.*
* [Ground Station delivery to S3](https://aws.amazon.com/about-aws/whats-new/2021/04/aws-ground-station-now-supports-data-delivery-to-amazon-s3/) → Announcement of a satellite downlink integration.
* [Monitoring long-running workflows](https://aws.amazon.com/blogs/architecture/field-notes-orchestrating-and-monitoring-complex-long-running-workflows-using-aws-step-functions/) → Architecture notes on orchestrating and observing complex jobs.
* [Scaling satellite processing](https://medium.com/fasal-engineering/building-a-robust-data-pipeline-for-processing-satellite-imagery-at-scale-808700b008cd) → Architecture article on imagery pipelines. The publisher blocked automated retrieval, so the scope comes from the original listing.

### AWS examples

* 🟡 [Automated Earth observation](https://aws.amazon.com/blogs/publicsector/automated-earth-observation-aws-ground-station-amazon-s3-data-delivery/) → Process a Ground Station data delivery. · *Requires Ground Station access.*
* 🟡 [Defect detection with serverless inference](https://aws.amazon.com/blogs/compute/using-artificial-intelligence-to-detect-product-defects-with-aws-step-functions/) → Process uploaded images through an AWS model. · *Requires AWS deployment permissions.*
* 🟡 [Earth observation with foundation models](https://aws.amazon.com/blogs/machine-learning/revolutionizing-earth-observation-with-geospatial-foundation-models-on-aws/) → Follow a cloud foundation model walkthrough. · *Requires AWS model deployment access.*
* 🟡 [Geospatial foundation models on AWS](https://github.com/aws-samples/sample-geospatial-foundation-models-on-aws) → Deploy and fine-tune a geospatial model. · *Requires AWS resources and input data.*
* 🟡 [Large-scale Dask and Jupyter analysis](https://aws.amazon.com/blogs/publicsector/analyze-terabyte-scale-geospatial-datasets-with-dask-and-jupyter-on-aws/) → Run distributed geospatial analysis on Kubernetes. · *Requires a funded AWS cluster.*
* 🟡 [Mangrove mapping](https://aws.amazon.com/blogs/machine-learning/part-2-identify-mangrove-forests-using-satellite-image-features-using-amazon-sagemaker-studio-and-amazon-sagemaker-autopilot/) → Build a SageMaker Autopilot workflow. · *Requires prepared features and SageMaker.*
* 🟡 [SageMaker defect detection](https://github.com/awslabs/sagemaker-defect-detection) → Fine-tune a model on labelled images. · *Requires SageMaker training access.*
* 🟡 [Solar plant detection on AWS](https://github.com/FederCO23/AWS-ML_Satellite_Deployment) → Serve predictions and mosaic the results. · *Requires AWS access, licence unclear.*
* 🟡 [Tracking computer vision on SageMaker](https://aws.amazon.com/blogs/machine-learning/improve-ml-developer-productivity-with-weights-biases-a-computer-vision-example-on-amazon-sagemaker/) → Log training runs to Weights & Biases. · *Requires AWS and W&B accounts.*
* 🟡 [YOLOv8 on SageMaker](https://aws.amazon.com/blogs/machine-learning/hosting-yolov8-pytorch-model-on-amazon-sagemaker-endpoints/) → Serve a PyTorch detector on a managed endpoint. · *Requires a SageMaker endpoint.*
* [Invasive tree fern detection](https://aws.amazon.com/blogs/machine-learning/automated-scalable-and-cost-effective-ml-on-aws-detecting-invasive-australian-tree-ferns-in-hawaiian-forests/) → Case study of scalable inference on Hawaiian imagery.
* [Processing imagery in low Earth orbit](https://www.aboutamazon.com/news/aws/how-do-you-process-space-data-and-imagery-in-low-earth-orbit) → Overview of onboard compute and downlink constraints.
* [Satellogic data access](https://aws.amazon.com/blogs/publicsector/satellogic-makes-earth-observation-data-more-accessible-affordable-aws/) → Case study of imagery distribution through AWS.
* [SkyWatch imagery processing](https://aws.amazon.com/blogs/storage/how-skywatch-built-its-imagery-solution-using-aws-lambda-and-amazon-efs/) → Case study on scaling serverless satellite workloads.

## Google Cloud

* 🟡 [BigQuery](https://cloud.google.com/bigquery) → Analyse spatial data with SQL. · *Requires Google project access.*
* 🟡 [CARTO for BigQuery](https://carto.com/bigquery-tiler/) → Visualise spatial queries on a map. · *Requires CARTO and BigQuery access.*
* 🟡 [Cloud Run](https://cloud.google.com/run) → Deploy a containerised inference service. · *Requires Google Cloud deployment permissions.*
* 🟡 [Cloud Storage](https://cloud.google.com/storage) → Store imagery and model artefacts. · *Requires cloud storage permissions.*
* 🟡 [Google Cloud AI platform](https://cloud.google.com/vertex-ai) → Run managed model training and deployment. · *Requires Google Cloud project access.*
* 🟡 [Presto embeddings](https://nasaharvest.github.io/presto-embeddings/) → Deploy a TorchServe container for Earth Engine inference. · *Requires cloud access and legacy TorchServe.*
* [Airbus on Google Cloud](https://cloud.google.com/customers/airbus) → Case study on hosting and processing Earth observation data.

## Microsoft Azure

* 🟡 [AI for Earth datasets](https://github.com/microsoft/AIforEarthDataSets) → Load environmental data using demonstration notebooks. · *Dataset endpoints need checking.*
* 🟡 [Azure Orbital Analytics samples](https://github.com/Azure/Azure-Orbital-Analytics-Samples) → Run geospatial inference with Synapse. · *Archived Azure examples need compatibility checks.*
* 🟡 [ShipDetection](https://github.com/microsoft/ShipDetection) → Detect ships in imagery using Custom Vision. · *Custom Vision retirement announced.*
* 🟡 [SwimmingPoolDetection](https://github.com/retkowsky/SwimmingPoolDetection) → Import labelled aerial imagery into Custom Vision. · *Custom Vision retirement announced.*
* [Azure Synapse geospatial architecture](https://docs.microsoft.com/en-us/azure/architecture/industries/aerospace/geospatial-processing-analytics) → Reference architecture for lakehouse processing and visualisation.

## Web apps

* 🟢 [cropcircles](https://github.com/doersino/cropcircles) → Crop circular irrigation fields in aerial images.
* 🟢 [django-large-image](https://github.com/ResonantGeoData/django-large-image) → Serve large image tiles from Django.
* 🟢 [Flask vector tiles](https://github.com/mblackgeo/flask-vector-tiles) → Serve Natural Earth boundaries with PostGIS.
* 🟢 [localtileserver](https://github.com/banesullivan/localtileserver) → View a local raster through a tile endpoint.
* 🟡 [bokeh-tiler](https://github.com/avanetten/bokeh-tiler) → Explore SpaceNet imagery with a Bokeh server. · *Example uses AWS credentials.*
* 🟡 [Cloud removal deployment](https://github.com/XavierJiezou/cloud-removal-deploy) → Serve a cloud removal model through Flask. · *Requires separate weights, licence unclear.*
* 🟡 [Crash severity web app](https://github.com/SoySauceNZ/web-app) → Display predictions for road imagery. · *Requires a separate prediction backend.*
* 🟡 [Earth Classification API](https://github.com/conlamon/satellite-classification-flask-api) → Classify satellite tiles from location requests. · *Requires tile database and trained model.*
* 🟡 [FastMap](https://github.com/butlerbt/FastMap) → Serve a segmentation model with Flask. · *No clear software licence.*
* 🟡 [Flask geocoding app](https://github.com/mblackgeo/flask-geocoding-webapp) → Run a geocoding interface locally. · *No clear software licence.*
* 🟡 [Flask map tutorial](https://github.com/kdmayer/flask_tutorial) → Build a database-backed interactive map. · *No clear software licence.*
* 🟡 [Greppo](https://github.com/greppo-io/greppo) → Build a geospatial dashboard in Python. · *Check current geospatial dependencies.*
* 🟡 [Greppo dashboard tutorial](https://towardsdatascience.com/build-a-geospatial-dashboard-in-python-using-greppo-60aff44ba6c9) → Visualise a dataset using GeoPandas and Greppo. · *Package versions are unpinned.*
* 🟡 [Leaflet, FastAPI and Postgres](https://geo.rocks/post/leaflet-geoman-fastapi-postgis/) → Query a spatial database from a web map. · *Requires separate database setup.*
* 🟡 [SlumMappingViaRemoteSensingImagery](https://github.com/hamna-moieez/SlumMappingViaRemoteSensingImagery) → Review Mask R-CNN segmentation predictions. · *Checkpoint setup and licence unclear.*
* 🟡 [staticmaps-function](https://github.com/pamelafox/staticmaps-function) → Generate maps with a FastAPI Azure Function. · *No clear software licence.*
* 🟡 [Wildfire detection](https://github.com/shrey24/wildfire-detection-from-satellite-images-ml) → Classify satellite imagery in a Flask app. · *Versions and licensing are unclear.*

## Onboard inference

Onboard filtering can reduce downlink volume. Test memory, power and latency limits on the target hardware and measure the cost of missing a rare event.

* 🟡 [RaVAEn](https://github.com/spaceml-org/RaVAEn) → Evaluate a change detector for onboard prioritisation. · *Verify external data and checkpoint paths.*
* 🟡 [Spresense and Edge Impulse](https://www.hackster.io/dhruvsheth_/to-space-and-beyond-with-edgeimpulse-and-sony-s-spresense-d87a70) → Train and deploy a small onboard classifier. · *Requires hardware and Edge Impulse access.*
* [AWS compute in orbit](https://aws.amazon.com/blogs/publicsector/aws-successfully-runs-aws-compute-machine-learning-services-orbiting-satellite-first-space-experiment/) → Report on an in-orbit compute experiment.
* [Flood Detection on Low Cost Orbital Hardware](https://arxiv.org/pdf/1910.03019.pdf) → Research on flood mapping from satellite imagery.
* [Intel onboard processing](https://techcrunch.com/2020/10/20/intel-is-providing-the-smarts-for-the-first-satellite-with-local-ai-processing-on-board/) → Report on filtering satellite observations in orbit.
* [Jetson nanosatellite](https://news.developer.nvidia.com/lockheed-martin-usc-jetson-nanosatellite/) → Announcement of a Lockheed Martin and USC research payload.
* [Model compression in space](https://medium.com/gsi-technology/an-overview-of-model-compression-techniques-for-deep-learning-in-space-3fd8d4ce84e5) → Overview of reducing memory and compute requirements onboard.
* [Palantir Edge AI in space](https://blog.palantir.com/edge-ai-in-space-93d793433a1e) → Onboard inference case study and mission constraints.
* [Sony Spresense in space](https://developer.spresense.sony-semicon.com/posts/sonys-spresense-microcontroller-board-launched-into-space) → Hardware mission report and vision applications.
* [Spiral Blue](https://spiralblue.space/) → Overview of commercial space computing hardware.
* [WorldFloods in space](https://watchers.news/2021/07/11/worldfloods-ai-pioneered-at-oxford-for-global-flood-mapping-launches-into-space/) → Launch report on satellite flood mapping.
