<img src="https://github.com/The-dEnd/Crop-Search-DSP/blob/master/logo_lascrav.jpg" width="200" />
[Version Française ici, English version below]



## Français
Version publique de production de l'application PoinçonLab, développée par Mehdi Benmouloud, Yacine Benosmane, Malcom Carlet, Justin Emanuel et Georgios Stephanou, étudiants du master MIASHS de l'Université Paul Valéry de Montpellier, durant l'année 2024-2025.

Une nouvelle version de l'entraînement ResNet, plus ergonomique, est en cours de développement pas Maxime Huart. Contrairement à la version initiale, elle utilise de larges portions de code assisté par IA (Claude Sonnet 5.5). La version initiale est stockée dans le dossier "original_legacy_resnet_project".

L'application est destinée à entraîner des modèles pour reconnaître des motifs. Elle est initialement prévue pour détecter des motifs de poinçons sur céramique sur le site de production de Lac Cravieros à Fanjeaux (Aude), mais peut être adaptée à d'autres contextes. Une application en interface graphique peut être ajoutée sur ces modèles, comme par exemple [l'application Crop Search DSP](https://github.com/The-dEnd/Crop-Search-DSP).

Elle comporte deux modèles principalement, utilisés successivement. Pour plus de détails sur les modèles et le code, vous pouvez consulter [cette vidéo](https://www.canal-u.tv/chaines/inrap/ia-et-innovations-numeriques-usages-et-enjeux-en-archeologie/reconnaissance-par).

### YOLOv5
Ce modèle est destiné à "encadrer" les zones comportant des motifs d'intérêts. Il n'y a normalement pas besoin de le réentrainer si vous comptez l'appliquer à des motifs discrets (motifs bien séparés, dont les limites sont clairement visibles). Le modèle "[best.pt](https://github.com/The-dEnd/Crop-Search-DSP/tree/master/models)" devrait suffire.

Il peut être réentrainé en utilisant le dossier "yolo_training".


### ResNet34
Ce modèle est destiné à identifier et classifier les motifs présents dans les zones isolées par YOLOv5.

Le processus de réentrainement détaillé dans le dossier "resnet_training" génère un modèle (deux fichiers .pth et .pkl), qui peut ensuite être utilisé.



Si vous avez des questions, que vous repérez un problème, ou que vous avez besoin d'aide pour adapter l'outil à vos propres besoins, merci d'envoyer un mail à ⅿａхіⅿе.hսａгt60@ⅼａροѕtе.ոеt (retapez l'adresse manuellement, j'ai ajouté des caractères homoglyphiques et un copier-coller ne fonctionnera pas).

=========================
## English

Public release of the PoinçonLab application, developed by Mehdi Benmouloud, Yacine Benosmane, Malcom Carlet, Justin Emanuel and Georgios Stephanou, who are students at Montpellier Paul Valéry University over school year 2024-2025.

A newer, more ergonomic, version of ResNet training is under development by Maxime Huart. Most of the code was generated with AI assistance (Claude Sonnet 5.5). Initial version is available in folder "original_legacy_resnet_project".

The application's purpose is training ML models to spot patterns. It has initially been designed to identify die patterns on ceraminc sherds unearthed at Fanjeaux (France) workshop, but can potentially fit other purposes. A GUI application can be stacked over the models, such as e.g. [Crop Search DSP](https://github.com/The-dEnd/Crop-Search-DSP).

The application has two main ML models, used one after the other. For more details ont structure, please refer to [this video](https://www.canal-u.tv/chaines/inrap/ia-et-innovations-numeriques-usages-et-enjeux-en-archeologie/reconnaissance-par) (in French)


### YOLOv5
This models frames areas of interest with bounding boxes. There is normally no need to retrain it, if the patterns you want to spot are isolated, and can be easily isolated. The "[best.pt](https://github.com/The-dEnd/Crop-Search-DSP/tree/master/models)" model should be enough.

The model can be retrained using the "yolo_training" folder.


### ResNet34
This model aim is identifying and labelling die patterns present within YOLOv5-spotted bounding boxes.

Retraining it can be done using "resnet_training" folder, and generates two files (.pth and .pkl) that can be used.



If you spot a bug, or require assistance to adapt the script to your needs, please reach out to:
ⅿａхіⅿе.hսａгt60@ⅼａροѕtе.ոеt
(retype manually, it contains homoglyphic characters and cannot be directly copy-pasted)
