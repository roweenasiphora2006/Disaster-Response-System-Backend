Keep updating with every commit.

I've gone through Copilot's repository analysis. Let me explain what was actually built, what work was done, how the models work, what has been executed, and—most importantly—what is still missing.

The first thing to understand is that this repository is not just a model implementation. It contains an entire satellite-based building damage assessment pipeline.

However, there is an important distinction:

- The repository contains code for training a model from the xBD-S12 dataset.
- It also contains code for using already-trained models from Hugging Face.
- The evidence shows that the pretrained models were actually used for inference.
- There is no convincing evidence that the training pipeline in this repository was ever executed.

Let's break it down.

# 1. What is this project?

# xBD-S12

Multimodal satellite-based building damage assessment

The project's purpose is to identify buildings affected by natural disasters and classify their damage using satellite imagery.

Imagine a region before and after a flood.

You have two types of satellite imagery:

1. SAR (Sentinel-1): Uses radar signals. It can capture information even when there is cloud cover or poor visibility.
2. Optical (Sentinel-2): Captures conventional satellite imagery, providing visual information about the Earth's surface.

The project combines these two sources, compares the pre-disaster and post-disaster imagery, and predicts:

- Where buildings are located.
- Which buildings are intact.
- Which buildings are damaged.

[Sentinel-2 cloudless 2024 | EOX](https://images.openai.com/static-rsc-4/-PPrQfK5bVcBOgpbKKMPiEHKpId64i1YHInDHnKA9K7GbwIIoXuy9ipXMXsa9iPnpbNA6jqrExCPUGFWVlXqlhpjrg9abJxIDU-QurMgB0hvoH8diabbM0ie1KdPVQ6YoM-8qCYaIPJSj5tzCCpp4rB81cjnSVLZ8DqeNELu05Y?purpose=inline)

[ESA - Receding waters](https://images.openai.com/static-rsc-4/07CRVw1EnSp6IPjGQ9hhm-e7u1hl-sWK_3414OuT3pzBx8qHB2LBs4NS78w1OEbHFzx0mfixD4BP8jQFjUuQeUVjJC_DVm3HX3wCfRas7ZUr8P1yUPCRruTWY_-Me94DT3M93Sa9sRI12tbmOew-8gdi92aSb8xtkMpZnKWRYZg?purpose=inline)

[MS4D-Net: Multitask-Based Semi-Supervised Semantic Segmentation Framework with Perturbed Dual Mean Teachers for Building Damage Assessment from High-Resolution Remote Sensing Imagery | MDPI](https://images.openai.com/static-rsc-4/nbpeYvYTtDya_P7MpqF-rxBiVT3gGTiMC09SLAHvlZ8_KFRoBIsPmVTlp4iIMprpad6txsGqTnZls74IJxgeeK6v43uSEGWEFCZe8_q4E0F3KaPJ5cjNjdN7EJf_IPMxzXk2XtTauQ14wsHosx2fKM4h8qEgEQJ-BbGp75EG-5k?purpose=inline)

7

In simple terms:

Input: Satellite images before and after a disaster.

Output: A georeferenced map showing predicted building locations and their damage categories.

This is a semantic segmentation problem: instead of simply predicting one label for an entire image, the model assigns a category to individual pixels.

# 2. What datasets were used?

The main dataset is xBD-S12, derived from the original xBD dataset.

The local metadata contains:

| Property               | Count   |
| ---------------------- | ------- |
| Image patch records    | 10,315  |
| Disaster events        | 16      |
| Training-event patches | 8,738   |
| Testing-event patches  | 1,577   |
| Building annotations   | 372,052 |

The building annotations include:

| Building category | Count   |
| ----------------- | ------- |
| Intact            | 274,856 |
| Minor damage      | 31,746  |
| Major damage      | 27,984  |
| Destroyed         | 25,605  |
| Unclassified      | 11,861  |

### What imagery does it contain?

The dataset has three modalities:

[Vision Transformer for Flood Detection Using Satellite Images from Sentinel-1 and Sentinel-2](https://images.openai.com/static-rsc-4/br-2XpJJ_gqBOnIqWe8BWqOuSxf39r1v7HHqeuZKV5DtwVZT5FlfoP_lfxwxVSHJWEs6IiWhDgjl94eWKue_BD8uptc_j7KcpEcCjxL1dbORKlQ8YWJQ4HgYT7A_24Ifq8MPHuNxdk2-KTsBZv7gWcKM8sWyPPZsZVNySK1k45U?purpose=inline)

Sentinel-1 (SAR)

Two radar bands: VV and VH. These provide information about surface characteristics and changes.

[Изучение изображения — спектральное разрешение | Documentation](https://images.openai.com/static-rsc-4/SfwIjhBqZOJr9QpVJF96XsjTKN4V3LgnPCc-nAKHAmwE65io9DkVQ3OaayIVk7L2WJnhMLx4nTuwLp6zUyg3Fx8qhDMw6Mkmkxxjijs3cy4i3EimGpHhn-H4iTwLUu-j1dak-xwIoGpeKwA11kJEIC97GZA3KvFMpGcySI5jRzM?purpose=inline)

Sentinel-2 (Optical)

Twelve spectral bands: B1–B9, B8A, B11 and B12.

[File:Warsaw by Sentinel-2, 2020-06-01.jpg - Wikimedia Commons](https://images.openai.com/static-rsc-4/6qhUec7Gudb-6c52DRCchFD5Eq-SvIZQYrlFXkIens4xwBDYH-ArUbJzmc1l_DLG-ATbAgDrmMHLxcX3dSD6qVjY4xsQEgEhLpMKmoT7uFZi-Guld1Yis_9BRxgHf2I3sqcxZZL_FSkMGoCuqsSeZ9tytPDgF1nr2QIzUBu5T3o?purpose=inline)

Sentinel-2 TCI

True Colour Image, essentially an RGB visualization.

Each patch is 128 × 128 pixels, approximately 4 metres ground sampling distance.

The original xBD dataset provides high-resolution pre-disaster and post-disaster imagery, along with building damage annotations.

The project combines these with Sentinel imagery to create a multimodal dataset.

Where did the data come from?

- Original xBD: xView2.
- Processed xBD-S12: Zenodo.
- Sentinel-1: Google Earth Engine.
- Sentinel-2: ESA Copernicus data, accessed using `phidown`.

# 3. What preprocessing was performed?

Before images can be passed to a deep learning model, they need to be prepared.

The repository implements the following pipeline.

## Data preprocessing pipeline

1. Geospatial alignment

   The original xBD imagery is aligned using geospatial metadata, projected coordinate systems and UTM information.

   The code creates Virtual Raster files (VRTs) with corrected georeferencing.
2. Building mask generation

   Building polygons from xBD annotation JSON files are converted into raster masks.

   Each building pixel gets a damage label.
3. Normalization

   Sentinel-1 and Sentinel-2 bands are normalized using their respective 1st and 99th percentile statistics.
4. Class simplification

   Minor, major and destroyed damage classes can be merged into a single damaged category.
5. Mask downsampling

   The original 1024 × 1024 masks are reduced to 128 × 128 using categorical majority-class reduction.
6. Data augmentation

   Horizontal flips, vertical flips and 90-degree rotations are applied consistently to the images and masks.

The final segmentation classes are:

| Label | Meaning           |
| ----- | ----------------- |
| 0     | Background        |
| 1     | Intact building   |
| 2     | Damaged building  |
| 99    | Ignored / no-data |

There is also a separate localization task that identifies buildings without distinguishing their damage severity.

# 4. Which models and methods were used?

This is one of the most important parts of the repository.

There are two model architectures implemented for training.

## A. U-Net

[#14 Coding U-Net Architecture from Scratch](https://images.openai.com/static-rsc-4/TgSLb9QeBpNJzxknIavvCePO8Jmexa4LZu5AHqdj3yVxk23MzE-FGHtGXhsSqzwbJQURQ_pHmLUzrV-007Ydi95CvYQZZTtkMDkp93DYLvpKBgevuREWbC6aPf3ardogP4heQ70POBw97dT2fgxropvcaT_aGgjSb3sJZOtoInM?purpose=inline)

[linkedin.com](https://www.linkedin.com/pulse/14-coding-u-net-architecture-from-scratch-riya-chhikara-xbvte?utm_source=chatgpt.com)

U-Net is a convolutional neural network commonly used for image segmentation.

It has two major parts:

- Encoder: extracts features from the input image.
- Decoder: reconstructs a spatial segmentation map from those features.

The repository implements `UNetWithInputSkip`, which wraps a U-Net from the `segmentation-models-pytorch` library and adds an additional convolutional block.

## B. Siamese U-Net with late fusion

[【论文笔记】FC-EF,FC-Siam-conc,FC-Siam-diff：用于变化检测的全卷积孪生神经网络-CSDN博客](https://images.openai.com/static-rsc-4/w7spemd63efqJOSOuJnX1oD8PoBmz4_T5bTWjtdUOKYV_vDF0NSww6WhiItfThC3KIZ59pdVhePEys-JEnD7I77H91Ly64VuNlP0TDW-DuUQyVANvshMgEF5-72ioMgrWQ3qtSwk7UQyFehR4Xw_yeKNS8aqg5TBGMXpHxnCa2M?purpose=inline)

[blog.csdn.net](https://blog.csdn.net/zuzhiang/article/details/114437773?utm_source=chatgpt.com)

This is the default architecture in the training configuration.

It works like this:

1. The pre-disaster image enters the first branch.
2. The post-disaster image enters the second branch.
3. Both branches share the same U-Net weights.
4. The resulting feature maps are concatenated.
5. A convolutional classifier generates the final segmentation.

This is called late fusion because the two sets of extracted features are combined after the U-Net feature extraction.

The default encoder is ResNet-34 with ImageNet initialization.

Important distinction: The Siamese U-Net is the configured training architecture. The pretrained models used in the recorded inference runs are identified as `UNetWithInputSkip`. They are not necessarily the same architecture.

# 5. How was training designed?

The repository has a complete training implementation.

It uses:

- PyTorch
- Segmentation Models PyTorch
- Hydra configuration
- AdamW optimizer
- Cross-entropy loss
- Cosine learning-rate scheduling
- Weighted sampling
- Weights & Biases logging

The configured parameters are:

| Parameter           | Configured value           |
| ------------------- | -------------------------- |
| Epochs              | 40                         |
| Batch size          | 8                          |
| Learning rate       | 0.0005                     |
| Weight decay        | 0.0001                     |
| Random seed         | 42                         |
| Data-loader workers | 8                          |
| Validation fraction | 15%                        |
| Optimizer           | AdamW                      |
| Loss                | Cross-entropy              |
| Scheduler           | Warm-up + cosine annealing |

### Training, validation and testing

The metadata divides the data by disaster event.

Event-based dataset split

# 8,738

Training-event patches

# 1,577

Held-out test-event patches

Approximately 84.7% training events and 15.3% test events.

The training-event patches are further divided:

- Approximately 7,427 training patches.
- Approximately 1,311 validation patches.

  These are calculated from the metadata and configured 15% split, not recorded training-run counts.

The intended process is:

1. Train the model using the training split.
2. Evaluate it on the validation split after every epoch.
3. Save the latest checkpoint.
4. Save the best checkpoint when the validation score improves.
5. Use the best checkpoint for testing.

The selection metric for multiclass segmentation is:

\\[ F1\_{final}=0.3F1\_{loc}+0.7F1\_{dmg} \\]

However, here's the important finding:

Training not verified

There are no local training checkpoints, training logs, loss curves, or WandB records establishing that this training pipeline was actually executed.

So we can explain how training was designed, but we cannot claim that these 40 epochs were completed.

# 6. What was actually executed?

This is where the repository becomes particularly interesting.

The developers used pretrained models hosted on Hugging Face instead of relying on a locally trained model.

They loaded six checkpoints:

| Model purpose                  | Checkpoints            |
| ------------------------------ | ---------------------- |
| Building localization          | Seed 1, Seed 2, Seed 3 |
| Building damage classification | Seed 1, Seed 2, Seed 3 |

These models are from the [xBD-S12 Hugging Face collection](https://huggingface.co/collections/prs-eth/xbd-s12?utm_source=chatgpt.com).

### How inference works

## Pretrained inference pipeline

Four satellite inputs

Pre-Sentinel-1 + Post-Sentinel-1

Pre-Sentinel-2 + Post-Sentinel-2

Input validation and normalization

Check CRS, dimensions, band count, pixel alignment and values.

Localization ensemble

3 models

Predicts building probabilities.

Damage ensemble

3 models

Predicts intact/damaged classes.

Ensemble predictions

Average the logits from the three models in each ensemble.

Final segmentation

Combine building localization with damage classification.

Georeferenced prediction maps and statistics

The localization ensemble averages three models and converts the output into probabilities.

Pixels with a localization probability greater than 0.5 are classified as building pixels.

The damage ensemble predicts intact or damaged classes. These predictions are combined with the localization mask to produce the final map.

This is an ensemble approach: multiple models contribute to the final prediction rather than relying on one checkpoint.

# 7. What experiments and inference runs were performed?

Copilot found evidence of three main inference experiments.

## Experiment 1: xBD-S12 validation patches

Inference completed

Seven patches from held-out disaster events were processed.

| Disaster            | Patches |
| ------------------- | ------- |
| Nepal flooding      | 1       |
| Santa Rosa wildfire | 3       |
| Hurricane Matthew   | 3       |
| Total               | 7       |

Each patch was processed using all six pretrained models.

The logs indicate that inference was completed on the CPU.

Here are the predicted pixel distributions:

| Patch               | Background | Intact | Damaged |
| ------------------- | ---------- | ------ | ------- |
| Nepal flood         | 11,225     | 4,161  | 998     |
| Santa Rosa 1        | 8,386      | 6,726  | 1,272   |
| Santa Rosa 2        | 14,632     | 65     | 1,687   |
| Santa Rosa 3        | 15,799     | 294    | 291     |
| Hurricane Matthew 1 | 16,104     | 4      | 276     |
| Hurricane Matthew 2 | 16,359     | 0      | 25      |
| Hurricane Matthew 3 | 16,378     | 0      | 6       |

Each patch has 16,384 pixels.

These numbers tell us what the model predicted, not whether those predictions were correct.

For example, the first Santa Rosa patch has a substantial number of predicted intact and damaged pixels. The Hurricane Matthew patches have very few predicted building pixels.

These differences need to be checked against actual ground-truth annotations.

## Experiment 2: Palisades wildfires

Smoke test completed

The project also contains a Palisades wildfire example.

The purpose was to test whether the pretrained inference pipeline could process another disaster area's Sentinel imagery.

The recorded output:

| Category   | Predicted pixels |
| ---------- | ---------------- |
| Background | 16,384           |
| Intact     | 0                |
| Damaged    | 0                |

This is an all-background prediction.

It is not evidence that there were no damaged buildings. It could indicate that the model did not detect buildings in that particular input chip.

The smoke test demonstrates that the inference pipeline ran, but the prediction itself requires investigation.

## Experiment 3: Goalpara, Assam, 2024

There is also a separate experiment for Goalpara, Assam.

This one is interesting because the repository contains a separate preparation script, `prepare_goalpara_assam_2024.py`.

The workflow involved preparing Sentinel inputs for a disaster region using:

- Existing Sentinel-1 imagery.
- Sentinel-2 imagery obtained through the Earth Search STAC endpoint.
- Geospatial alignment and preprocessing.
- The same pretrained inference pipeline.

The recorded prediction:

| Category   | Predicted pixels |
| ---------- | ---------------- |
| Background | 15,095           |
| Intact     | 1,206            |
| Damaged    | 83               |

The model localized 1,289 pixels as buildings, approximately 7.87% of the image.

However, the execution log records a `KeyError: 'building_counts'` during README generation after inference.

This means the prediction artifacts were generated, but the overall run did not finish cleanly.

Also, this experiment is separate from the seven-patch xBD-S12 validation.

# 8. What outputs does the project generate?

The inference pipeline produces several different outputs.

[XView 2 Challenge | Part 1: Getting Started | by Lezwon Castelino | Medium](https://images.openai.com/static-rsc-4/1XwpRlnnatwgkhztUbHANX9KT3SkRR0sA3Y6qAorx-vT_VKs5BCYYrBAdXn8F0N-9qubhJjDbl9i73i5Ny0nhicnH9WOlWskzlFWkwaJSBkh1XHAqSDtn88uG_PTJIOTWZ_An04hs_hq-xtasEFD9xDeIuCJYFMmuTRnMZ3Z9b4?purpose=inline)

1\. Damage map

`damage_map.tif` and `damage_map.png`

Shows background, intact buildings and damaged buildings.

[Frontiers | Deep Learning for Understanding Satellite Imagery: An Experimental Survey](https://images.openai.com/static-rsc-4/tkJNzrH2VNG8617Nrb0_8rhlhiDTtpB6DQhflc0ixVJDbVB8SRIjS3DncQnU3mimjgpu9FTyQwA75GVbtks0AZ9baGmUzT4NKzcwCHRZE6urXslYCNE8jQ6O6o6ckldfuU2eA0KUJci6l8SbxW_dLPNcAHlewaq6rZeTjcaSeBI?purpose=inline)

2\. Localization probability map

`localization_probability.tif`

Stores the probability of each pixel belonging to a building.

[Deep Learning-Based Building Extraction from Remote Sensing Images: A Comprehensive Review](https://images.openai.com/static-rsc-4/t_R61qF_KNQ7O5O6ZuM2p4VTf4PJzEuDVyuqgn41ZKVxYt0pCGsrnYxFZqGE2n-ZG5TsIZA5uosLRIWWhaqTh5w-r_iQU13aTCpqRuQrSgAovIsVLukXdbnKOahq3DLJW3u4T-e0_IjiDFClNKLxwzeiJeGUw6mwWxXCzHZjHzM?purpose=inline)

3\. Localization mask

`localization_mask.tif` and `localization_mask.png`

Binary representation of detected building pixels.

[Improving Disaster Response with Deep Learning in ArcGIS](https://images.openai.com/static-rsc-4/g10FrQnoA99XLoDUcZLyypAo-xaXpvAXLaMVya6G9CzHgGXXAnBW6IQJV6sws23ItcVlB6nO-HHEOlnIuP8r21LRCLpZFrTUgcsLo5p6LOcDq6p5sWmyMVZoLnik-Hu9rKI3SXxLivVwY9gT0TGppajGqhTuy_dZdqIiUm09KUo?purpose=inline)

4\. Run summary and visualization

`run_summary.json`, logs, provenance metadata and an HTML validation dashboard.

Stores prediction statistics, input details, model identifiers and execution information.

The GeoTIFF outputs retain geospatial information, meaning predictions can be placed back onto their corresponding geographical locations.

This is particularly important because the project is intended to be used for geographical disaster assessment, not merely image classification.

# 9. Was evaluation actually performed?

The repository implements an evaluation framework.

It includes metrics such as:

- Precision
- Recall
- F1-score
- Intersection over Union (IoU)
- Mean IoU
- Confusion matrix
- Overall accuracy

It also implements the xBD-style final F1 score:

\\[ F1\_{final}=0.3F1\_{loc}+0.7F1\_{dmg} \\]

But there is a major limitation.

The original xBD ground-truth labels required for evaluating the seven patches were missing locally.

The project therefore has prediction results, but not actual measured model performance on those patches.

There is a separate evaluator, `scripts/evaluate_xbd_s12.py`, which checks raster alignment and calculates the metrics when genuine ground-truth masks are supplied.

Copilot found that this evaluator was tested using synthetic temporary rasters. That verifies some evaluator functionality, not the model's accuracy.

# 10. What else was developed?

Beyond the ML pipeline, there are additional system components.

## A. Local disaster assessment application

The repository includes a local HTTP application under:

- `src/application/`
- `web/`
- `docs/LOCAL_APP.md`

It has:

- A Python backend.
- An application service layer.
- Dataset and event management.
- Result storage.
- A browser-based frontend.
- API tests.

This is intended to provide an interface for viewing and working with disaster assessment results.

It is important to understand that this is a separate application layer around the model outputs. It does not mean the entire emergency response platform has already been implemented.

## B. Geospatial utilities

There are also utilities for:

- Coordinate transformations.
- Raster alignment.
- Google Earth Engine access.
- Sentinel data acquisition.
- Geospatial geometry processing.
- Time and date handling.

These are important because satellite imagery from different sensors and acquisition dates must be spatially compatible.

## C. Visualization and reporting

The project contains:

- A seven-patch validation dashboard.
- Per-patch prediction visualizations.
- Execution logs.
- JSON run summaries.
- Ground-truth checklists.
- Visual inspection reports.

So there has been work beyond simply loading a model and generating a prediction.

# 11. What is complete and what is not?

This is probably the most important section to understand before deciding what to work on next.

| Component                         | Actual status                                               |
| --------------------------------- | ----------------------------------------------------------- |
| xBD-S12 dataset metadata          | Available                                                   |
| Processed dataset archive         | Downloaded locally, not fully extracted                     |
| Data preprocessing implementation | Implemented                                                 |
| U-Net and Siamese U-Net           | Implemented                                                 |
| Training pipeline                 | Implemented, execution unverified                           |
| Pretrained Hugging Face models    | Used successfully                                           |
| Seven-patch inference             | Completed                                                   |
| Palisades smoke test              | Completed, all-background prediction                        |
| Goalpara inference                | Prediction artifacts present, post-inference error recorded |
| Prediction visualization          | Implemented                                                 |
| Geospatial output generation      | Implemented                                                 |
| Evaluation metrics                | Implemented                                                 |
| Real ground-truth evaluation      | Not completed                                               |
| Local assessment application      | Implemented, tests not verified as executed                 |

There are also some technical issues:

1. The default weighted sampler expects pixel-count metadata fields that are absent from the inspected local GeoJSON.
2. The dataset setup script can mistakenly assume the dataset is ready simply because its directory exists.
3. Original xBD images and annotations are missing.
4. There are no local training checkpoints or training logs.
5. The Goalpara experiment has a provenance-related README-generation error.
6. The repository has only one visible Git commit, so its development history cannot be reconstructed from Git.

# 12. What does all of this mean for the project you're working on?

I want to distinguish what this existing repository gives you from what you would still need to build for a complete disaster management system.

The existing project essentially gives you the satellite-based damage assessment engine.

It already has a way to:

- Obtain pre- and post-disaster satellite imagery.
- Combine SAR and optical information.
- Detect buildings.
- Classify building damage.
- Generate georeferenced prediction maps.
- Produce visualizations and prediction statistics.

But a complete emergency management system requires considerably more.

For example:

| Your intended functionality           | Does xBD-S12 provide it?                                             |
| ------------------------------------- | -------------------------------------------------------------------- |
| Building damage detection             | Yes                                                                  |
| Building damage classification        | Yes                                                                  |
| Building localization                 | Yes                                                                  |
| Affected area mapping                 | Partially, through geospatial predictions                            |
| Damaged road detection                | Not established                                                      |
| Road accessibility assessment         | No                                                                   |
| Severity assessment at regional level | Not fully                                                            |
| Safe route generation                 | No                                                                   |
| Volunteer/responder management        | No                                                                   |
| Emergency alerts                      | No                                                                   |
| Live incident reporting               | No                                                                   |
| Interactive emergency management map  | A basic visualization foundation exists, but not the complete system |

## 13. What should you take away from this analysis?

Think of the existing repository as three layers:

Existing foundation

Layer 1 — Satellite intelligence

xBD-S12, pretrained U-Net models, SAR–optical fusion, building localization, damage classification and prediction maps.

Needs development

Layer 2 — Disaster analysis

Damage severity aggregation, affected area estimation, road damage detection, accessibility analysis and risk prioritization.

Needs development

Layer 3 — Emergency response

Interactive map, responder and volunteer roles, alerts, incident reporting, resource allocation and safe routing.





## System Archi Diagram (current existing):
<img width="495" height="740" alt="image" src="https://github.com/user-attachments/assets/045fc8e2-3c25-410e-9fb9-88c7b8b89944" />

## Training / validation / testing diagram
<img width="1382" height="157" alt="image" src="https://github.com/user-attachments/assets/2c866f5b-9d36-4ea4-aa63-78e032f88856" />
