# Machine Learning: ASL Recognition & Generative Modeling 🧠🔤

A repository containing two advanced projects on **Computer Vision**, **Classification Algorithms**, and **Deep Generative Models**.
Developed for the *Machine Learning (MYE002)* course at the **University of Ioannina**.

![Python](https://img.shields.io/badge/Language-Python-3776AB)
![Scikit-Learn](https://img.shields.io/badge/Library-Scikit--Learn-F7931E)
![TensorFlow](https://img.shields.io/badge/Framework-TensorFlow-FF6F00)
![Deep Learning](https://img.shields.io/badge/Method-Generative%20AI-purple)

## 📂 Project 1: Hand Sign Recognition Challenge

An extensive comparative study of classical machine learning and deep learning models to classify American Sign Language (ASL) images.

### 🎯 Objective
To evaluate and select the best classification algorithm to accurately recognize 24 distinct ASL characters (28x28 grayscale images) and decrypt a hidden phrase provided by the instructor.

### 🛠️ Methodology
* **Preprocessing:** Normalization of pixel values and train/validation splitting.
* **Model Training & Tuning:** Conducted rigorous Hyperparameter Tuning via `GridSearchCV` (3-fold cross-validation) on multiple algorithms:
    * **SVM:** Tested linear, RBF, and cosine similarity kernels.
    * **FNN (MLP):** Tested architectures with 1, 2, and 3 hidden layers (128 neurons each, ReLU).
    * **k-Nearest Neighbors (kNN):** Evaluated various neighbors and distance metrics (Euclidean, Manhattan, Cosine).
    * **Decision Trees & Ensembles:** Tuned standalone Trees, Random Forests (Bagging), and AdaBoost (Boosting).
    * **CNNs:** Built and evaluated multiple convolutional architectures in TensorFlow.

### 📊 Key Findings
* Both the **CNN** (2 Layers: 16 & 32 kernels) and the **kNN** (k=1, metric=cosine) achieved a perfect **100.00% accuracy** on the validation set.
* The Cosine Similarity metric proved exceptionally robust for image pattern matching, ignoring absolute brightness differences.
* The optimized kNN model successfully decrypted the hidden phrase challenge: `YISCYXVSNGDTFASIMMFXXQRCGXCWIL`.

### 📸 Results
![kNN Confusion Matrix](screenshots/knn_confusion_matrix.png)

---

## 🔮 Project 2: Representation Learning, Clustering & Generative Modeling

A deep dive into unsupervised learning, exploring how Autoencoders compress image data and how Generative Models can synthesize completely new ASL signs.

### 🎯 Objective
To perform dimensionality reduction, cluster latent representations, and compare unconditional vs. conditional generative models (VAE vs. CVAE).

### ⚙️ Implementation Details
* **Feature Extraction (Autoencoders):** Trained CNN Autoencoders to compress the 784-dimensional images into dense latent spaces of M=2, M=10, and M=50.
* **Clustering:**
    * Applied **K-Means** on the M=50 latent space, using the *Silhouette Score* to determine the optimal number of clusters.
    * Performed **Hierarchical Agglomerative Clustering** comparing Ward, Complete, and Average linkage criteria, visualized via Dendrograms.
* **Generative Models:**
    * Implemented a **Variational Autoencoder (VAE)** using the reparameterization trick to learn the continuous latent distributions of the dataset.
    * Implemented a **Conditional VAE (CVAE)** by injecting One-Hot encoded labels into both the encoder and decoder to control the generation process.

### 📊 Key Findings
* **Latent Space Classification:** Projecting data to M=50 retained enough spatial information to achieve ~77.5% classification accuracy, compared to just ~18% in M=2.
* **VAE vs. AE for Clustering:** The VAE's KL Divergence penalty enforces a continuous and dense latent space, making it mathematically superior for clustering compared to the fragmented space of a standard Autoencoder.
* **Disentanglement in CVAE:** The CVAE successfully separated "style" from "class". When given random noise alongside a specific class label, it generated highly targeted, crisp ASL characters, significantly outperforming the blurry generations of the unconditional VAE and the noisy reconstructions of PCA.

### 📸 Generative Results
![CVAE Generation Comparison](screenshots/cvae_generation.png)

---

## 🚀 How to Run

### HW1 (Classification Challenge)
1. Install dependencies:
    ```bash
    pip install pandas numpy matplotlib scikit-learn==1.8.0 tensorflow joblib
    ```
2. Place the `sign_mnist_train.csv` file in the same directory.
3. Run the Jupyter Notebook `ML_Homework1_SignLanguage.ipynb` sequentially.
4. The best model will be exported as `best_model.pkl`.

### HW2 (Generative Modeling)
1. Ensure TensorFlow is configured for GPU execution (recommended for faster VAE/CVAE training).
2. Place both `sign_mnist_train.csv` and `sign_mnist_test.csv` in the directory.
3. Run the Jupyter Notebook `Homework2.ipynb`.
*Note: Hierarchical clustering on 27,455 samples is memory-intensive; ensure adequate system RAM.*

## 📄 Reports
For full architectural details, mathematical analysis, and performance metrics:
* [HW1: Classification & Hidden Phrase Report](HW1_Classification/ML_Homework1_SignLanguage.pdf)
* [HW2: Representation & Generative Modeling Report](HW2_Generative_Models/Homework2.pdf)

## 👨‍💻 Author
**Panagiotis Paraskevopoulos**
*Student, Dept. of Computer Engineering and Informatics, UOI*
[GitHub Profile](https://github.com/panagiotispar)