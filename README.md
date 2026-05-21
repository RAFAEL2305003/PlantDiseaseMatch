# Plant Disease Match

Aplicação que utiliza processamento e análise de imagens, computação paralela e distribuída para identificar doenças em plantas, frutas, legumes.

## Alunos integrantes da equipe

* Camila Moreira Lopes
* Fernando Campos Silva Dal' Maria
* Rafael Rodrigues Oliveira  
* Yuri de Oliveira Silva

## Professores responsáveis

* Henrique Cota de Freitas
* Alexei Manso Correa Machado

## Montagem da base de dados
| X                                                                           | Conteúdo                                                      | Autores                                |
|-----------------------------------------------------------------------------|---------------------------------------------------------------|----------------------------------------|
| PlantVillage                                                                | 54.306 imagens, 38 classes, tamanho 256 x 256.                | Mohanty, S. P. et al. (2016)           |
| Rice Leaf Disease and Pest Dataset Overview                                 | 2.769 imagens, 7 classes, tamanhos variados.                  | Rifat, Shakhawat Hossain et al. (2022) |
| RoCoLe                                                                      | 1.560 imagens, 3 classes, tamanhos variados.                  | Parraga-Alava, J. et al. (2019)        |
| Comprehensive Lemon Leaf Disease Dataset for Advanced Detection and ...     | 1.354 imagens, 9 classes, 800 x 800.                          | Siam, A K M Fazlul Kobir et al. (2024) |
| Images of Soybean Leaves                                                    | 6.410 imagens, 3 classes, tamanhos variados.                  | Mignoni, Maria Eloisa (2021)           |
| Beans                                                                       | 1.295 imagens, 3 classes, tamanhos variados.                  | Lab. Ma (2021)                         |
| A Citrus Fruits and Leaves Dataset for Detection and Classification ...     | 759 imagens, 4 classes, 256 x 256.                            | Rauf, H. T. et al. (2019)              |
| Sugarcane Leaf Dataset                                                      | 6748 imagens,  11 classes, tamanhos variados.                 | Thite, S. et al. (2023)                |


## Instruções de utilização
Siga os passos abaixo para clonar o repositório e configurar o ambiente corretamente.

### 1. Clonar o repositório
```bash
git clone https://github.com/ICEI-PUC-Minas-CC-TI/plmg-cc-ti6-2025-1-g04-plant_disease_match.git
```
### 2. Acessar o diretório do projeto
```bash
cd plmg-cc-ti6-2025-1-g04-plant_disease_match/
```
### 3. Criar o ambiente virtual
```bash
python3 -m venv .venv # Para Linux/Mac
py -m venv .venv # Para Windows
```
### 4. Ativar o ambiente virtual
```bash
source .venv/bin/activate  # Para Linux/Mac
.venv\Scripts\activate # Para Windows
```
### 5. Instalar dependências
```bash
pip install -r Codigo/requirements.txt
```

## Referências

1. Mignoni, Maria Eloisa (2021), “Images of Soybean Leaves”, Mendeley Data, V1, doi: 10.17632/bycbh73438.1

2. Mohanty, S. P., Hughes, D. P., and Salath´e, M. (2016). Using deep learning for image-based plant disease detection. Frontiers in Plant Science, 7.

3. Parraga-Alava, J., Cusme, K., Loor, A., and Santander, E. (2019). Rocole: A robusta coffee leaf images dataset for evaluation of machine learning based methods in plant diseases recognition. Data in Brief, 25:104414.

4. Rauf, H. T., Saleem, B. A., Lali, M. I. U., Khan, M. A., Sharif, M., and Bukhari, S. A. C. (2019). A citrus fruits and leaves dataset for detection and classification of citrus diseases through machine learning. Data in Brief, 26:104340.

5. Rifat, Shakhawath Hossain; Layes, Tanvir Almas; Hasan, Afif; Mojumdar, Mayen Uddin (2024), “Rice Leaf Disease and Pest Dataset Overview”, Mendeley Data, V1, doi: 10.17632/vwv3nry3wr.1

6. Siam, A. K. M. F. K., Bishshash, P., Nirob, M. A. S., Mamun, S. B., Assaduzzaman, M., and Noori, S. R. H. (2025). A comprehensive image dataset for the identification of lemon leaf diseases and computer vision applications. Data in Brief, 58:111244.

7. Thite, Sandip; Suryawanshi, Yogesh; PATIL, Kailas; chumchu, prawit (2023), “Sugarcane Leaf Dataset”, Mendeley Data, V1, doi: 10.17632/355y629ynj.1

8. Lab, M. A. (2020). Bean disease dataset. Available at: https://www.tensorflow.org/datasets/catalog/beans?hl=pt-br

## Vídeos
### Sprint 1:
https://youtu.be/hvXM27gh-vg

### Sprint 2:
https://youtu.be/DoBFxn27Qnw

### Sprint 3: 
https://youtu.be/vH4HF8yhVvc?si=AsuWDoQM5j-UTx1u

### Pitch Final:
https://youtu.be/lbZ2rsjj-wY