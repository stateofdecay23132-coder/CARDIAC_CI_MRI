# Phase 3H

Разность равна первому методу минус второй. Для HFEN и valK меньше лучше.
Единица сравнения — скан. Интервалы 95% рассчитаны по 10 000 парных бутстрэп-выборок при n ≥ 5.
Разные сканы могут принадлежать одному человеку. R8× — основная проверка. Остальные сравнения исследовательские.
С PromptMR+ сравниваются RSS и согласие сегментаций nnU-Net. Комплексная проекция и valK сравнивают два решения SENSE.
Методы с суффиксом expected предсказывают средний зашумлённый RSS по модели пропущенных отсчётов.
Суффикс dc обозначает прямой RSS после подстановки измеренных линий. Без суффикса показан модуль решения.
Используйте phase3h_cases.csv для проверки покрытия миокарда ROI и пропущенных метрик.
Низкий сигнал определяется по временной мощности комплексной проекции ≤ 2v и не является маской лёгких.

**Неполный прогон или расхождение контрольных метрик. Вывод об общем превосходстве не делается.**
fs_0161_0_55T.h5 R8x_vista ref_frame_diff=1
fs_0161_0_55T.h5 R8x_vista ref_fac_diff=0.17820017820017853
fs_0161_0_55T.h5 R12x_vista ref_frame_diff=1
fs_0161_0_55T.h5 R12x_vista ref_fac_diff=0.17820017820017853
fs_0121_0_55T.h5 R8x_vista ref_fac_diff=-0.3105590062111787
fs_0121_0_55T.h5 R12x_vista ref_fac_diff=-0.3105590062111787
## Сигнал и согласие с nnU-Net полного RSS

Основная группа unseen_by_3h. Δ = Harmonic SENSE минус указанный метод, без коррекции RSS.
Для HD95 (мм) и |ΔFAC| (п.п.) лучше меньше. В скобках число валидных пар.
Маски автоматические. Отсутствие фазы сети исключает прямое сравнение комплексного сигнала с ней.

|Режим|Группа|Метод|SENSE|Complex|HFEN SENSE|valK|Dice ED/ES|HD95 LV+MYO|Ошибка FAC Auto|Ошибка FAC Oracle|
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
|R12x_vista|all|fista|+0.88272 (36)|+0.97663 (36)|-0.01689 (36)|-0.04832 (36)|+0.00485 (36)|-0.08781 (36)|-1.02289 (36)|+2.19106 (36)|
|R12x_vista|all|prompt|—|—|—|—|+0.01985 (36)|-1.62810 (36)|+0.11477 (36)|+3.76737 (36)|
|R12x_vista|nondev|fista|+0.90315 (34)|+0.98876 (34)|-0.01773 (34)|-0.04884 (34)|+0.00465 (34)|-0.09314 (34)|-1.16905 (34)|+2.24918 (34)|
|R12x_vista|nondev|prompt|—|—|—|—|+0.02246 (34)|-1.69472 (34)|-0.34258 (34)|+3.51733 (34)|
|R12x_vista|unseen_by_3h|fista|+0.90459 (32)|+0.99223 (32)|-0.01735 (32)|-0.05126 (32)|+0.00496 (32)|-0.10051 (32)|-1.25365 (32)|+2.36456 (32)|
|R12x_vista|unseen_by_3h|prompt|—|—|—|—|+0.02699 (32)|-1.75954 (32)|-0.63099 (32)|+3.42879 (32)|
|R12x_vista|pilot|fista|+0.53547 (2)|+0.77039 (2)|-0.00253 (2)|-0.03939 (2)|+0.00825 (2)|+0.00284 (2)|+1.46186 (2)|+1.20305 (2)|
|R12x_vista|pilot|prompt|—|—|—|—|-0.02440 (2)|-0.49544 (2)|+7.88975 (2)|+8.01808 (2)|
|R12x_vista|check|fista|+0.88006 (2)|+0.93325 (2)|-0.02385 (2)|-0.01022 (2)|-0.00034 (2)|+0.02482 (2)|+0.18460 (2)|+0.40307 (2)|
|R12x_vista|check|prompt|—|—|—|—|-0.05003 (2)|-0.65767 (2)|+4.27191 (2)|+4.93398 (2)|
|R12x_vista|0.55T|fista|+0.83700 (14)|+1.05954 (14)|-0.00653 (14)|-0.03169 (14)|+0.00862 (14)|-0.22170 (14)|-2.71627 (14)|+5.42873 (14)|
|R12x_vista|0.55T|prompt|—|—|—|—|-0.00102 (14)|-0.01064 (14)|+1.42639 (14)|+8.78208 (14)|
|R12x_vista|1.5T|fista|+0.90146 (11)|+0.94122 (11)|-0.02272 (11)|-0.04877 (11)|-0.00272 (11)|+0.00732 (11)|+0.32399 (11)|+0.27088 (11)|
|R12x_vista|1.5T|prompt|—|—|—|—|-0.02580 (11)|-0.97903 (11)|-0.50190 (11)|+2.78126 (11)|
|R12x_vista|3.0T|fista|+1.00812 (9)|+0.93676 (9)|-0.02907 (9)|-0.07562 (9)|+0.00746 (9)|-0.01594 (9)|-0.58709 (9)|-0.27886 (9)|
|R12x_vista|3.0T|prompt|—|—|—|—|+0.11796 (9)|-5.18914 (9)|-2.89960 (9)|-3.77264 (9)|
|R8x_vista|all|fista|+1.09850 (36)|+1.21758 (36)|-0.01802 (36)|-0.03015 (36)|-0.00312 (36)|+0.49641 (36)|+0.93965 (36)|+3.08235 (36)|
|R8x_vista|all|prompt|—|—|—|—|+0.00135 (36)|-0.08157 (36)|+1.61527 (36)|+2.03564 (36)|
|R8x_vista|nondev|fista|+1.12134 (34)|+1.23310 (34)|-0.01867 (34)|-0.03046 (34)|-0.00283 (34)|+0.52270 (34)|+0.94058 (34)|+3.18703 (34)|
|R8x_vista|nondev|prompt|—|—|—|—|+0.00140 (34)|-0.08535 (34)|+1.31971 (34)|+1.81049 (34)|
|R8x_vista|unseen_by_3h|fista|+1.11572 (32)|+1.23728 (32)|-0.01848 (32)|-0.03159 (32)|-0.00341 (32)|+0.55537 (32)|+1.01889 (32)|+3.38788 (32)|
|R8x_vista|unseen_by_3h|prompt|—|—|—|—|+0.00448 (32)|-0.09327 (32)|+1.24424 (32)|+1.74451 (32)|
|R8x_vista|pilot|fista|+0.71018 (2)|+0.95377 (2)|-0.00705 (2)|-0.02494 (2)|-0.00793 (2)|+0.04945 (2)|+0.92386 (2)|+1.30276 (2)|
|R8x_vista|pilot|prompt|—|—|—|—|+0.00046 (2)|-0.01731 (2)|+6.63972 (2)|+5.86316 (2)|
|R8x_vista|check|fista|+1.21129 (2)|+1.16626 (2)|-0.02166 (2)|-0.01245 (2)|+0.00641 (2)|+0.00000 (2)|-0.31245 (2)|-0.02652 (2)|
|R8x_vista|check|prompt|—|—|—|—|-0.04791 (2)|+0.04136 (2)|+2.52730 (2)|+2.86631 (2)|
|R8x_vista|0.55T|fista|+1.41852 (14)|+1.55787 (14)|-0.02149 (14)|-0.03061 (14)|-0.00793 (14)|+1.30661 (14)|+2.53139 (14)|+7.49309 (14)|
|R8x_vista|0.55T|prompt|—|—|—|—|-0.00157 (14)|-0.10377 (14)|+1.87900 (14)|+2.45964 (14)|
|R8x_vista|1.5T|fista|+0.78603 (11)|+0.93616 (11)|-0.01036 (11)|-0.02451 (11)|-0.00059 (11)|+0.00000 (11)|-0.10927 (11)|+0.49336 (11)|
|R8x_vista|1.5T|prompt|—|—|—|—|+0.00063 (11)|-0.08440 (11)|+1.49015 (11)|+2.30129 (11)|
|R8x_vista|3.0T|fista|+1.06889 (9)|+1.09084 (9)|-0.02444 (9)|-0.03751 (9)|+0.00235 (9)|-0.05787 (9)|-0.25086 (9)|-0.21902 (9)|
|R8x_vista|3.0T|prompt|—|—|—|—|+0.00696 (9)|-0.05787 (9)|+0.24139 (9)|+0.20084 (9)|

## Диагностика ожидаемого RSS

|Режим|Группа|n|RSS PSNR против PromptMR+, дБ|95% ДИ|Побед|Δ миокард, дБ|Δ SENSE к FISTA, дБ|Δ valK к FISTA|
|---|---|---:|---:|---|---:|---:|---:|---:|
|R12x_vista|all|36|+3.864|[2.992, 4.671]|32|+1.837 (n=36)|+0.88272|-0.04832|
|R12x_vista|nondev|34|+3.868|[2.948, 4.728]|30|+1.772 (n=34)|+0.90315|-0.04884|
|R12x_vista|unseen_by_3h|32|+3.994|[3.013, 4.889]|28|+1.896 (n=32)|+0.90459|-0.05126|
|R12x_vista|pilot|2|+3.797|—|2|+2.939 (n=2)|+0.53547|-0.03939|
|R12x_vista|check|2|+1.853|—|2|-0.211 (n=2)|+0.88006|-0.01022|
|R12x_vista|0.55T|14|+3.835|[2.765, 4.881]|13|+1.601 (n=14)|+0.83700|-0.03169|
|R12x_vista|1.5T|11|+3.220|[0.996, 5.262]|8|+1.538 (n=11)|+0.90146|-0.04877|
|R12x_vista|3.0T|9|+4.711|[3.599, 5.784]|9|+2.323 (n=9)|+1.00812|-0.07562|
|R8x_vista|all|36|+2.269|[1.671, 2.914]|34|+0.790 (n=36)|+1.09850|-0.03015|
|R8x_vista|nondev|34|+2.235|[1.608, 2.932]|32|+0.753 (n=34)|+1.12134|-0.03046|
|R8x_vista|unseen_by_3h|32|+2.306|[1.647, 3.025]|30|+0.835 (n=32)|+1.11572|-0.03159|
|R8x_vista|pilot|2|+2.843|—|2|+1.416 (n=2)|+0.71018|-0.02494|
|R8x_vista|check|2|+1.100|—|2|-0.559 (n=2)|+1.21129|-0.01245|
|R8x_vista|0.55T|14|+1.177|[0.538, 1.896]|12|-0.178 (n=14)|+1.41852|-0.03061|
|R8x_vista|1.5T|11|+3.434|[2.228, 4.864]|11|+1.777 (n=11)|+0.78603|-0.02451|
|R8x_vista|3.0T|9|+2.416|[1.475, 3.331]|9|+0.949 (n=9)|+1.06889|-0.03751|

## R12x_vista

### all (n=36)

|Сравнение|Метрика|n|Δ|95% ДИ|Медиана Δ|Побед|
|---|---|---:|---:|---|---:|---:|
|harmonic_expected-prompt|psnr_roi|36|+3.8641|[2.9918, 4.6707]|+4.2676|32|
|harmonic_expected-prompt|psnr_full|36|+7.7911|[6.9334, 8.6268]|+7.6344|36|
|harmonic_expected-prompt|ssim_roi|36|+0.042411|[0.027529, 0.057169]|+0.044631|30|
|harmonic_expected-prompt|xt_ssim|36|+0.032598|[0.011415, 0.055668]|+0.031689|26|
|harmonic_expected-prompt|hfen_roi|36|-0.079489|[-0.10933, -0.050496]|-0.062868|30|
|harmonic_expected-prompt|anat_heart_psnr_db|36|+2.74|[1.9793, 3.4715]|+2.8628|31|
|harmonic_expected-prompt|anat_myo_psnr_db|36|+1.8367|[0.96015, 2.6785]|+2.0733|29|
|harmonic_expected-prompt|anat_lv_psnr_db|36|+2.7458|[1.8811, 3.5388]|+3.0198|33|
|fista_expected-prompt|psnr_roi|36|+3.0328|[2.1934, 3.7965]|+3.6108|32|
|fista_expected-prompt|psnr_full|36|+6.8688|[6.0036, 7.7117]|+6.5167|36|
|fista_expected-prompt|ssim_roi|36|+0.026791|[0.011729, 0.041657]|+0.03394|29|
|fista_expected-prompt|xt_ssim|36|+0.012304|[-0.009337, 0.035877]|+0.01193|21|
|fista_expected-prompt|hfen_roi|36|-0.064513|[-0.093873, -0.035622]|-0.060348|29|
|fista_expected-prompt|anat_heart_psnr_db|36|+2.0229|[1.2812, 2.742]|+2.0929|30|
|fista_expected-prompt|anat_myo_psnr_db|36|+1.1844|[0.31586, 2.0223]|+1.6219|24|
|fista_expected-prompt|anat_lv_psnr_db|36|+2.0383|[1.1964, 2.8185]|+2.391|30|
|harmonic_expected-fista_expected|psnr_roi|36|+0.83129|[0.68995, 0.99296]|+0.73741|36|
|harmonic_expected-fista_expected|psnr_full|36|+0.92237|[0.80429, 1.0533]|+0.80941|36|
|harmonic_expected-fista_expected|ssim_roi|36|+0.015619|[0.013403, 0.017866]|+0.014878|36|
|harmonic_expected-fista_expected|xt_ssim|36|+0.020295|[0.014185, 0.026563]|+0.018181|32|
|harmonic_expected-fista_expected|hfen_roi|36|-0.014976|[-0.021206, -0.0092031]|-0.0094565|27|
|harmonic_expected-fista_expected|anat_heart_psnr_db|36|+0.71711|[0.58122, 0.87273]|+0.55187|36|
|harmonic_expected-fista_expected|anat_myo_psnr_db|36|+0.65232|[0.50862, 0.82499]|+0.57227|35|
|harmonic_expected-fista_expected|anat_lv_psnr_db|36|+0.70745|[0.58109, 0.83906]|+0.61282|35|
|harmonic_expected-fista_expected|weak_nmse_contrib|36|-5.7704e-06|[-1.042e-05, -2.1864e-06]|-1.5069e-06|36|
|harmonic_expected-fista_expected|other_nmse_contrib|36|-0.00015012|[-0.00022134, -9.9856e-05]|-0.00010873|36|
|harmonic_expected-fista_expected|myo_hfen|36|-0.0032318|[-0.010749, 0.0032418]|+0.0021205|17|
|harmonic_expected-fista_expected|myo_nmse_contrib|36|-9.6226e-06|[-1.2909e-05, -6.6997e-06]|-5.7437e-06|35|
|harmonic_expected-fista_expected|nonmyo_nmse_contrib|36|-0.00014627|[-0.00021712, -9.6447e-05]|-0.00010183|36|
|harmonic_dc-fista_dc|psnr_roi|36|+0.52914|[0.4044, 0.66377]|+0.45236|35|
|harmonic_dc-fista_dc|psnr_full|36|+0.29381|[0.20259, 0.39418]|+0.16683|35|
|harmonic_dc-fista_dc|ssim_roi|36|+0.016338|[0.013831, 0.018937]|+0.014927|36|
|harmonic_dc-fista_dc|xt_ssim|36|+0.021986|[0.015132, 0.02905]|+0.017164|31|
|harmonic_dc-fista_dc|hfen_roi|36|-0.01759|[-0.023228, -0.012376]|-0.01295|32|
|harmonic_dc-fista_dc|anat_heart_psnr_db|36|+0.61747|[0.50395, 0.74691]|+0.50475|36|
|harmonic_dc-fista_dc|anat_myo_psnr_db|36|+0.72305|[0.60591, 0.83518]|+0.71398|35|
|harmonic_dc-fista_dc|anat_lv_psnr_db|36|+0.58713|[0.48035, 0.6998]|+0.53469|35|
|harmonic_dc-fista_dc|weak_nmse_contrib|36|+6.2987e-06|[6.4107e-07, 1.1506e-05]|+4.4478e-06|9|
|harmonic_dc-fista_dc|other_nmse_contrib|36|-0.0001503|[-0.0002254, -9.7606e-05]|-0.00010643|35|
|harmonic_dc-fista_dc|myo_hfen|36|-0.0098963|[-0.017834, -0.0035359]|-0.0049198|23|
|harmonic_dc-fista_dc|myo_nmse_contrib|36|-1.4438e-05|[-1.8322e-05, -1.0813e-05]|-9.6158e-06|35|
|harmonic_dc-fista_dc|nonmyo_nmse_contrib|36|-0.00012956|[-0.00020532, -7.6635e-05]|-7.4926e-05|35|
|harmonic-fista|psnr_roi|36|+0.47639|[0.35296, 0.60716]|+0.38874|35|
|harmonic-fista|psnr_full|36|+0.31569|[0.24621, 0.39565]|+0.22878|36|
|harmonic-fista|ssim_roi|36|+0.015537|[0.012621, 0.018488]|+0.015326|36|
|harmonic-fista|xt_ssim|36|+0.021674|[0.013999, 0.029569]|+0.019728|30|
|harmonic-fista|hfen_roi|36|-0.018755|[-0.024281, -0.013587]|-0.014907|33|
|harmonic-fista|anat_heart_psnr_db|36|+0.62521|[0.51479, 0.75078]|+0.5142|36|
|harmonic-fista|anat_myo_psnr_db|36|+0.76635|[0.64597, 0.88331]|+0.74931|35|
|harmonic-fista|anat_lv_psnr_db|36|+0.60101|[0.49471, 0.71298]|+0.55379|35|
|harmonic-fista|weak_nmse_contrib|36|+1.4557e-05|[6.6369e-06, 2.2556e-05]|+6.996e-06|6|
|harmonic-fista|other_nmse_contrib|36|-0.00015569|[-0.00023136, -0.00010194]|-0.00010775|35|
|harmonic-fista|myo_hfen|36|-0.012905|[-0.021424, -0.0062066]|-0.0084785|29|
|harmonic-fista|myo_nmse_contrib|36|-1.6485e-05|[-2.0846e-05, -1.2352e-05]|-1.0532e-05|35|
|harmonic-fista|nonmyo_nmse_contrib|36|-0.00012465|[-0.00020209, -7.0066e-05]|-6.7681e-05|31|
|harmonic-fista|sense_psnr_roi|36|+0.88272|[0.74299, 1.0373]|+0.80547|36|
|harmonic-fista|sense_hfen_roi|36|-0.01689|[-0.022871, -0.011231]|-0.010137|31|
|harmonic-fista|sense_xt_ssim|36|+0.024383|[0.017216, 0.03179]|+0.022748|31|
|harmonic-fista|complex_psnr|36|+0.97663|[0.85817, 1.1074]|+0.87679|36|
|harmonic-fista|dynamic_complex_psnr|36|+0.76766|[0.63501, 0.91734]|+0.5827|36|
|harmonic-fista|val_k_res|36|-0.048318|[-0.059305, -0.037694]|-0.042198|36|
|harmonic-fista|train_residual|36|-0.00054106|[-0.00066069, -0.00042182]|-0.00055356|33|
|harmonic-fista|myo_sense_psnr|36|+0.79129|[0.63539, 0.97969]|+0.71173|35|
|harmonic-fista|myo_sense_hfen|36|-0.0070625|[-0.015309, -4.3739e-05]|-0.00033278|19|
|harmonic-fista|mean_dice_edes|36|+0.0048461|[-0.00064232, 0.011192]|-0.0006051|18|
|harmonic-fista|lv_dice_edes|36|+0.0039661|[-0.0019531, 0.012252]|+0.00072293|18|
|harmonic-fista|myo_dice_edes|36|+0.0033583|[-0.004875, 0.01248]|-0.0059961|16|
|harmonic-fista|rv_dice_edes|30|+0.0022899|[-0.0028409, 0.0079475]|+0.0026437|17|
|harmonic-fista|lv_myo_hd95_mm|36|-0.087806|[-0.28486, 0.064941]|+0|10|
|harmonic-fista|lv_hd95_mm|36|-0.0039783|[-0.19884, 0.16526]|+0|7|
|harmonic-fista|myo_hd95_mm|36|-0.17163|[-0.41424, 0.0035412]|+0|12|
|harmonic-fista|rv_hd95_mm|30|-0.048851|[-0.28721, 0.2213]|+0|9|
|harmonic-fista|abs_lv_fac_err_auto_pp|36|-1.0229|[-3.384, 0.62357]|+0.39074|16|
|harmonic-fista|abs_lv_fac_err_oracle_pp|36|+2.1911|[-1.2975, 7.3004]|+0.83355|12|
|fista-prompt|psnr_roi|36|+0.84428|[-0.0062712, 1.6732]|+0.4528|22|
|fista-prompt|psnr_full|36|+0.46338|[-0.70585, 1.6745]|-0.5443|17|
|fista-prompt|ssim_roi|36|-0.016093|[-0.032971, 0.00083104]|-0.023552|14|
|fista-prompt|xt_ssim|36|-0.031911|[-0.054332, -0.0068208]|-0.034436|11|
|fista-prompt|hfen_roi|36|-0.046113|[-0.074948, -0.018215]|-0.037593|29|
|fista-prompt|anat_heart_psnr_db|36|+0.95851|[0.15487, 1.7548]|+0.25918|19|
|fista-prompt|anat_myo_psnr_db|36|-0.39242|[-1.311, 0.55541]|-0.34602|17|
|fista-prompt|anat_lv_psnr_db|36|+1.3118|[0.43465, 2.1553]|+1.2324|23|
|fista-prompt|mean_dice_edes|36|+0.015008|[-0.02728, 0.073573]|-0.0038802|15|
|fista-prompt|lv_dice_edes|36|+0.014765|[-0.015899, 0.067841]|-0.0075942|10|
|fista-prompt|myo_dice_edes|36|+0.018639|[-0.01791, 0.074443]|-0.0021344|15|
|fista-prompt|rv_dice_edes|30|+0.023339|[-0.072091, 0.117]|+0.0086056|18|
|fista-prompt|lv_myo_hd95_mm|36|-1.5403|[-4.1485, 0.034132]|+0|14|
|fista-prompt|lv_hd95_mm|36|-1.4458|[-3.6945, -0.11983]|+0|12|
|fista-prompt|myo_hd95_mm|36|-1.6348|[-4.7137, 0.37508]|+0|11|
|fista-prompt|rv_hd95_mm|30|-0.85387|[-5.5318, 4.0007]|-0.20326|18|
|fista-prompt|abs_lv_fac_err_auto_pp|36|+1.1377|[-2.9879, 5.001]|+2.4961|8|
|fista-prompt|abs_lv_fac_err_oracle_pp|36|+1.5763|[-4.4667, 7.229]|+2.3966|11|
|fista_dc-fista|psnr_roi|36|+0.49075|[0.40004, 0.58122]|+0.48832|36|
|fista_dc-fista|psnr_full|36|+1.4705|[1.2957, 1.6334]|+1.6864|36|
|fista_dc-fista|ssim_roi|36|+0.015643|[0.012544, 0.018767]|+0.015786|36|
|fista_dc-fista|xt_ssim|36|+0.015689|[0.011979, 0.019607]|+0.013652|35|
|fista_dc-fista|hfen_roi|36|-0.0070033|[-0.008378, -0.0056617]|-0.0074144|36|
|fista_dc-fista|anat_heart_psnr_db|36|+0.22899|[0.18416, 0.2756]|+0.21743|36|
|fista_dc-fista|anat_myo_psnr_db|36|+0.32431|[0.24649, 0.40539]|+0.34838|35|
|fista_dc-fista|anat_lv_psnr_db|36|+0.13913|[0.11382, 0.16495]|+0.14541|36|
|fista_dc-fista|weak_nmse_contrib|36|-5.309e-05|[-6.9736e-05, -3.7115e-05]|-4.3569e-05|35|
|fista_dc-fista|other_nmse_contrib|36|-8.9795e-05|[-0.00010979, -7.0908e-05]|-8.9191e-05|36|
|fista_dc-fista|myo_hfen|36|-0.0069197|[-0.0084179, -0.0055278]|-0.0069145|36|
|fista_dc-fista|myo_nmse_contrib|36|-7.0302e-06|[-9.5458e-06, -4.7473e-06]|-3.3679e-06|35|
|fista_dc-fista|nonmyo_nmse_contrib|36|-0.00013585|[-0.00016815, -0.00010472]|-0.00010802|36|
|fista_expected-fista_dc|psnr_roi|36|+1.6977|[1.2788, 2.1235]|+1.4988|35|
|fista_expected-fista_dc|psnr_full|36|+4.9349|[4.0185, 5.8328]|+5.8545|35|
|fista_expected-fista_dc|ssim_roi|36|+0.027241|[0.021871, 0.032634]|+0.028798|35|
|fista_expected-fista_dc|xt_ssim|36|+0.028526|[0.022456, 0.034727]|+0.027972|35|
|fista_expected-fista_dc|hfen_roi|36|-0.011397|[-0.013446, -0.0093472]|-0.012256|36|
|fista_expected-fista_dc|anat_heart_psnr_db|36|+0.8354|[0.63519, 1.0446]|+0.75637|35|
|fista_expected-fista_dc|anat_myo_psnr_db|36|+1.2525|[0.78271, 1.7381]|+0.98943|23|
|fista_expected-fista_dc|anat_lv_psnr_db|36|+0.58746|[0.46201, 0.71655]|+0.60782|33|
|fista_expected-fista_dc|weak_nmse_contrib|36|-8.7802e-05|[-0.00012106, -5.6322e-05]|-5.5213e-05|32|
|fista_expected-fista_dc|other_nmse_contrib|36|-0.00026405|[-0.00032962, -0.00020143]|-0.00021934|36|
|fista_expected-fista_dc|myo_hfen|36|-0.017583|[-0.022521, -0.013349]|-0.013091|35|
|fista_expected-fista_dc|myo_nmse_contrib|36|-1.8487e-05|[-2.7624e-05, -9.8747e-06]|-6.1792e-06|23|
|fista_expected-fista_dc|nonmyo_nmse_contrib|36|-0.00033336|[-0.00042052, -0.00024907]|-0.00027213|35|
|harmonic_dc-prompt|psnr_roi|36|+1.8642|[0.99377, 2.7106]|+1.5494|28|
|harmonic_dc-prompt|psnr_full|36|+2.2277|[1.123, 3.3741]|+1.4736|24|
|harmonic_dc-prompt|ssim_roi|36|+0.015888|[0.00047482, 0.031844]|+0.0073458|24|
|harmonic_dc-prompt|xt_ssim|36|+0.0057638|[-0.015059, 0.029713]|+0.0017727|19|
|harmonic_dc-prompt|hfen_roi|36|-0.070706|[-0.099917, -0.042339]|-0.054265|30|
|harmonic_dc-prompt|anat_heart_psnr_db|36|+1.805|[1.0024, 2.5939]|+1.321|30|
|harmonic_dc-prompt|anat_myo_psnr_db|36|+0.65493|[-0.21749, 1.5409]|+0.65752|20|
|harmonic_dc-prompt|anat_lv_psnr_db|36|+2.038|[1.1497, 2.8832]|+1.8674|30|
|harmonic-prompt|psnr_roi|36|+1.3207|[0.41824, 2.204]|+1.0516|23|
|harmonic-prompt|psnr_full|36|+0.77907|[-0.42475, 2.0355]|-0.24377|17|
|harmonic-prompt|ssim_roi|36|-0.0005555|[-0.017167, 0.01669]|-0.0097932|17|
|harmonic-prompt|xt_ssim|36|-0.010237|[-0.031844, 0.014789]|-0.017621|14|
|harmonic-prompt|hfen_roi|36|-0.064867|[-0.094204, -0.0365]|-0.047825|30|
|harmonic-prompt|anat_heart_psnr_db|36|+1.5837|[0.76313, 2.3886]|+1.0626|27|
|harmonic-prompt|anat_myo_psnr_db|36|+0.37393|[-0.52599, 1.2975]|+0.57943|19|
|harmonic-prompt|anat_lv_psnr_db|36|+1.9128|[1.012, 2.7686]|+1.745|30|
|harmonic-prompt|mean_dice_edes|36|+0.019854|[-0.022622, 0.078477]|-0.0046985|16|
|harmonic-prompt|lv_dice_edes|36|+0.018731|[-0.0099541, 0.070561]|-0.0098517|11|
|harmonic-prompt|myo_dice_edes|36|+0.021997|[-0.012551, 0.075949]|-0.0025931|16|
|harmonic-prompt|rv_dice_edes|30|+0.025629|[-0.070908, 0.1223]|+0.001438|19|
|harmonic-prompt|lv_myo_hd95_mm|36|-1.6281|[-4.2218, -0.059979]|+0|13|
|harmonic-prompt|lv_hd95_mm|36|-1.4498|[-3.7272, -0.068422]|+0|11|
|harmonic-prompt|myo_hd95_mm|36|-1.8064|[-4.8767, 0.13799]|+0|12|
|harmonic-prompt|rv_hd95_mm|30|-0.90272|[-5.6667, 3.9663]|-0.00326|15|
|harmonic-prompt|abs_lv_fac_err_auto_pp|36|+0.11477|[-3.4724, 3.0738]|+1.9074|7|
|harmonic-prompt|abs_lv_fac_err_oracle_pp|36|+3.7674|[0.20177, 7.4528]|+4.1559|6|

### nondev (n=34)

|Сравнение|Метрика|n|Δ|95% ДИ|Медиана Δ|Побед|
|---|---|---:|---:|---|---:|---:|
|harmonic_expected-prompt|psnr_roi|34|+3.868|[2.9475, 4.7277]|+4.2676|30|
|harmonic_expected-prompt|psnr_full|34|+7.7912|[6.8845, 8.6895]|+7.6344|34|
|harmonic_expected-prompt|ssim_roi|34|+0.042793|[0.027171, 0.058496]|+0.044631|28|
|harmonic_expected-prompt|xt_ssim|34|+0.033488|[0.011265, 0.058881]|+0.032529|24|
|harmonic_expected-prompt|hfen_roi|34|-0.079703|[-0.11195, -0.04983]|-0.062868|28|
|harmonic_expected-prompt|anat_heart_psnr_db|34|+2.73|[1.9285, 3.4997]|+2.8628|29|
|harmonic_expected-prompt|anat_myo_psnr_db|34|+1.7718|[0.85037, 2.6733]|+2.0733|27|
|harmonic_expected-prompt|anat_lv_psnr_db|34|+2.74|[1.8644, 3.5857]|+3.0198|31|
|fista_expected-prompt|psnr_roi|34|+3.0157|[2.1253, 3.8311]|+3.6108|30|
|fista_expected-prompt|psnr_full|34|+6.865|[5.9427, 7.7753]|+6.5167|34|
|fista_expected-prompt|ssim_roi|34|+0.026854|[0.010822, 0.042675]|+0.03394|27|
|fista_expected-prompt|xt_ssim|34|+0.012449|[-0.010455, 0.037645]|+0.01193|19|
|fista_expected-prompt|hfen_roi|34|-0.063755|[-0.094995, -0.033785]|-0.060348|27|
|fista_expected-prompt|anat_heart_psnr_db|34|+1.9978|[1.2135, 2.7594]|+2.0929|28|
|fista_expected-prompt|anat_myo_psnr_db|34|+1.1046|[0.1919, 2.0003]|+1.4601|22|
|fista_expected-prompt|anat_lv_psnr_db|34|+2.0191|[1.1584, 2.8452]|+2.391|28|
|harmonic_expected-fista_expected|psnr_roi|34|+0.85233|[0.70342, 1.0263]|+0.76138|34|
|harmonic_expected-fista_expected|psnr_full|34|+0.92612|[0.80552, 1.0631]|+0.80941|34|
|harmonic_expected-fista_expected|ssim_roi|34|+0.015939|[0.013653, 0.018274]|+0.015278|34|
|harmonic_expected-fista_expected|xt_ssim|34|+0.021039|[0.014736, 0.027572]|+0.019223|31|
|harmonic_expected-fista_expected|hfen_roi|34|-0.015948|[-0.022414, -0.009916]|-0.011925|26|
|harmonic_expected-fista_expected|anat_heart_psnr_db|34|+0.73228|[0.58727, 0.90039]|+0.55458|34|
|harmonic_expected-fista_expected|anat_myo_psnr_db|34|+0.66724|[0.51746, 0.85324]|+0.61138|33|
|harmonic_expected-fista_expected|anat_lv_psnr_db|34|+0.72092|[0.58867, 0.86433]|+0.64099|33|
|harmonic_expected-fista_expected|weak_nmse_contrib|34|-6.0611e-06|[-1.0938e-05, -2.2699e-06]|-1.6459e-06|34|
|harmonic_expected-fista_expected|other_nmse_contrib|34|-0.00015615|[-0.00022912, -0.00010303]|-0.00010923|34|
|harmonic_expected-fista_expected|myo_hfen|34|-0.0039504|[-0.012052, 0.0029898]|-0.00060454|17|
|harmonic_expected-fista_expected|myo_nmse_contrib|34|-9.9613e-06|[-1.3413e-05, -6.9079e-06]|-6.5608e-06|33|
|harmonic_expected-fista_expected|nonmyo_nmse_contrib|34|-0.00015225|[-0.00022542, -9.948e-05]|-0.00010399|34|
|harmonic_dc-fista_dc|psnr_roi|34|+0.54376|[0.41415, 0.68712]|+0.45236|33|
|harmonic_dc-fista_dc|psnr_full|34|+0.2929|[0.20164, 0.3967]|+0.16683|33|
|harmonic_dc-fista_dc|ssim_roi|34|+0.01661|[0.014038, 0.019326]|+0.014927|34|
|harmonic_dc-fista_dc|xt_ssim|34|+0.022662|[0.015657, 0.030068]|+0.017164|30|
|harmonic_dc-fista_dc|hfen_roi|34|-0.018476|[-0.024295, -0.013043]|-0.013296|31|
|harmonic_dc-fista_dc|anat_heart_psnr_db|34|+0.63045|[0.51113, 0.77141]|+0.52758|34|
|harmonic_dc-fista_dc|anat_myo_psnr_db|34|+0.72152|[0.60121, 0.84141]|+0.71398|33|
|harmonic_dc-fista_dc|anat_lv_psnr_db|34|+0.60111|[0.48941, 0.72118]|+0.55607|33|
|harmonic_dc-fista_dc|weak_nmse_contrib|34|+6.6411e-06|[6.1123e-07, 1.1991e-05]|+5.077e-06|8|
|harmonic_dc-fista_dc|other_nmse_contrib|34|-0.00015641|[-0.00023322, -0.00010062]|-0.00011044|33|
|harmonic_dc-fista_dc|myo_hfen|34|-0.010703|[-0.019239, -0.0039741]|-0.0056344|23|
|harmonic_dc-fista_dc|myo_nmse_contrib|34|-1.4809e-05|[-1.8772e-05, -1.0997e-05]|-1.0879e-05|33|
|harmonic_dc-fista_dc|nonmyo_nmse_contrib|34|-0.00013495|[-0.00021334, -7.9096e-05]|-7.5573e-05|33|
|harmonic-fista|psnr_roi|34|+0.48719|[0.3604, 0.62493]|+0.38874|33|
|harmonic-fista|psnr_full|34|+0.3169|[0.2457, 0.40094]|+0.22878|34|
|harmonic-fista|ssim_roi|34|+0.015704|[0.012772, 0.018763]|+0.015326|34|
|harmonic-fista|xt_ssim|34|+0.02228|[0.014508, 0.030692]|+0.019728|29|
|harmonic-fista|hfen_roi|34|-0.019538|[-0.025301, -0.014171]|-0.015792|31|
|harmonic-fista|anat_heart_psnr_db|34|+0.63654|[0.52012, 0.77287]|+0.53469|34|
|harmonic-fista|anat_myo_psnr_db|34|+0.7612|[0.63769, 0.88594]|+0.74408|33|
|harmonic-fista|anat_lv_psnr_db|34|+0.61341|[0.50143, 0.73266]|+0.56271|33|
|harmonic-fista|weak_nmse_contrib|34|+1.5416e-05|[7.1499e-06, 2.3707e-05]|+9.9017e-06|5|
|harmonic-fista|other_nmse_contrib|34|-0.00016173|[-0.00023991, -0.00010452]|-0.00011798|33|
|harmonic-fista|myo_hfen|34|-0.01361|[-0.022744, -0.0065933]|-0.0088698|27|
|harmonic-fista|myo_nmse_contrib|34|-1.6871e-05|[-2.1349e-05, -1.253e-05]|-1.1952e-05|33|
|harmonic-fista|nonmyo_nmse_contrib|34|-0.00012945|[-0.00020937, -7.1834e-05]|-6.7681e-05|30|
|harmonic-fista|sense_psnr_roi|34|+0.90315|[0.75718, 1.0709]|+0.81894|34|
|harmonic-fista|sense_hfen_roi|34|-0.017735|[-0.024004, -0.01182]|-0.013749|30|
|harmonic-fista|sense_xt_ssim|34|+0.02518|[0.017864, 0.032876]|+0.022748|30|
|harmonic-fista|complex_psnr|34|+0.98876|[0.86626, 1.1276]|+0.91706|34|
|harmonic-fista|dynamic_complex_psnr|34|+0.78945|[0.65105, 0.94773]|+0.63382|34|
|harmonic-fista|val_k_res|34|-0.048843|[-0.060383, -0.037871]|-0.042198|34|
|harmonic-fista|train_residual|34|-0.0005369|[-0.0006623, -0.0004134]|-0.00055356|31|
|harmonic-fista|myo_sense_psnr|34|+0.80305|[0.64235, 1.0028]|+0.71486|33|
|harmonic-fista|myo_sense_hfen|34|-0.0077193|[-0.016666, -0.0003093]|-0.001597|19|
|harmonic-fista|mean_dice_edes|34|+0.004646|[-0.0009251, 0.011223]|-0.0006051|17|
|harmonic-fista|lv_dice_edes|34|+0.0042354|[-0.0019851, 0.012842]|+0.0009115|17|
|harmonic-fista|myo_dice_edes|34|+0.0025952|[-0.0053356, 0.012434]|-0.0059961|15|
|harmonic-fista|rv_dice_edes|29|+0.0025591|[-0.0026836, 0.0084202]|+0.0030283|17|
|harmonic-fista|lv_myo_hd95_mm|34|-0.093139|[-0.30056, 0.067182]|+0|9|
|harmonic-fista|lv_hd95_mm|34|-0.0060094|[-0.20705, 0.17946]|+0|7|
|harmonic-fista|myo_hd95_mm|34|-0.18027|[-0.4282, 0.0060891]|+0|11|
|harmonic-fista|rv_hd95_mm|29|-0.064061|[-0.30657, 0.21001]|+0|9|
|harmonic-fista|abs_lv_fac_err_auto_pp|34|-1.169|[-3.703, 0.55006]|+0.178|16|
|harmonic-fista|abs_lv_fac_err_oracle_pp|34|+2.2492|[-1.4856, 7.694]|+0.83355|12|
|fista-prompt|psnr_roi|34|+0.84149|[-0.053415, 1.7335]|+0.4528|20|
|fista-prompt|psnr_full|34|+0.40903|[-0.7993, 1.6965]|-0.60639|15|
|fista-prompt|ssim_roi|34|-0.015905|[-0.033394, 0.002744]|-0.024079|14|
|fista-prompt|xt_ssim|34|-0.030444|[-0.053962, -0.0032967]|-0.032301|11|
|fista-prompt|hfen_roi|34|-0.045559|[-0.076045, -0.016408]|-0.037593|27|
|fista-prompt|anat_heart_psnr_db|34|+0.9326|[0.090433, 1.787]|+0.01428|17|
|fista-prompt|anat_myo_psnr_db|34|-0.51235|[-1.4702, 0.48495]|-0.54892|15|
|fista-prompt|anat_lv_psnr_db|34|+1.2946|[0.388, 2.1981]|+1.2324|22|
|fista-prompt|mean_dice_edes|34|+0.017811|[-0.027121, 0.081528]|-0.0038802|14|
|fista-prompt|lv_dice_edes|34|+0.016579|[-0.015532, 0.07301]|-0.0067732|10|
|fista-prompt|myo_dice_edes|34|+0.022586|[-0.015473, 0.081634]|-0.0021344|14|
|fista-prompt|rv_dice_edes|29|+0.02393|[-0.074325, 0.1207]|+0.01101|17|
|fista-prompt|lv_myo_hd95_mm|34|-1.6016|[-4.4119, 0.078075]|+0|13|
|fista-prompt|lv_hd95_mm|34|-1.4888|[-3.8875, -0.089364]|+0|11|
|fista-prompt|myo_hd95_mm|34|-1.7144|[-5.0964, 0.42269]|+0|10|
|fista-prompt|rv_hd95_mm|29|-0.87971|[-5.7572, 4.161]|-0.30203|17|
|fista-prompt|abs_lv_fac_err_auto_pp|34|+0.82647|[-3.4687, 4.9092]|+2.3438|8|
|fista-prompt|abs_lv_fac_err_oracle_pp|34|+1.2682|[-5.1146, 7.2829]|+1.9713|11|
|fista_dc-fista|psnr_roi|34|+0.48408|[0.39458, 0.57507]|+0.48832|34|
|fista_dc-fista|psnr_full|34|+1.4794|[1.2993, 1.6423]|+1.7163|34|
|fista_dc-fista|ssim_roi|34|+0.015569|[0.012476, 0.018677]|+0.015786|34|
|fista_dc-fista|xt_ssim|34|+0.015165|[0.011517, 0.019037]|+0.013302|33|
|fista_dc-fista|hfen_roi|34|-0.0068002|[-0.0081784, -0.0054546]|-0.0070508|34|
|fista_dc-fista|anat_heart_psnr_db|34|+0.22389|[0.17739, 0.2704]|+0.19956|34|
|fista_dc-fista|anat_myo_psnr_db|34|+0.32368|[0.24067, 0.40569]|+0.34838|33|
|fista_dc-fista|anat_lv_psnr_db|34|+0.13451|[0.10856, 0.1603]|+0.14405|34|
|fista_dc-fista|weak_nmse_contrib|34|-5.4322e-05|[-7.152e-05, -3.8031e-05]|-4.3569e-05|33|
|fista_dc-fista|other_nmse_contrib|34|-9.1765e-05|[-0.00011237, -7.1777e-05]|-9.5136e-05|34|
|fista_dc-fista|myo_hfen|34|-0.006742|[-0.0082978, -0.0052926]|-0.0068733|34|
|fista_dc-fista|myo_nmse_contrib|34|-7.2025e-06|[-9.8012e-06, -4.745e-06]|-3.3033e-06|33|
|fista_dc-fista|nonmyo_nmse_contrib|34|-0.00013888|[-0.00017212, -0.00010631]|-0.00012714|34|
|fista_expected-fista_dc|psnr_roi|34|+1.6901|[1.2714, 2.1267]|+1.4988|33|
|fista_expected-fista_dc|psnr_full|34|+4.9766|[4.0383, 5.8935]|+5.8545|33|
|fista_expected-fista_dc|ssim_roi|34|+0.027191|[0.021822, 0.032475]|+0.028798|33|
|fista_expected-fista_dc|xt_ssim|34|+0.027728|[0.021764, 0.033822]|+0.027972|33|
|fista_expected-fista_dc|hfen_roi|34|-0.011395|[-0.013465, -0.0093289]|-0.012256|34|
|fista_expected-fista_dc|anat_heart_psnr_db|34|+0.84126|[0.6346, 1.0487]|+0.75637|33|
|fista_expected-fista_dc|anat_myo_psnr_db|34|+1.2932|[0.81564, 1.7896]|+0.98943|22|
|fista_expected-fista_dc|anat_lv_psnr_db|34|+0.58994|[0.45573, 0.72155]|+0.65019|31|
|fista_expected-fista_dc|weak_nmse_contrib|34|-8.9815e-05|[-0.00012456, -5.6985e-05]|-5.5213e-05|30|
|fista_expected-fista_dc|other_nmse_contrib|34|-0.0002721|[-0.00033945, -0.00020636]|-0.00026209|34|
|fista_expected-fista_dc|myo_hfen|34|-0.017993|[-0.023054, -0.013696]|-0.013091|34|
|fista_expected-fista_dc|myo_nmse_contrib|34|-1.9288e-05|[-2.8844e-05, -1.0102e-05]|-6.1792e-06|22|
|fista_expected-fista_dc|nonmyo_nmse_contrib|34|-0.00034263|[-0.00043178, -0.00025557]|-0.00030808|33|
|harmonic_dc-prompt|psnr_roi|34|+1.8693|[0.95683, 2.7721]|+1.5494|26|
|harmonic_dc-prompt|psnr_full|34|+2.1813|[1.0257, 3.4094]|+1.0893|22|
|harmonic_dc-prompt|ssim_roi|34|+0.016274|[-0.00010049, 0.033732]|+0.0073458|22|
|harmonic_dc-prompt|xt_ssim|34|+0.0073834|[-0.014259, 0.033728]|+0.0028841|18|
|harmonic_dc-prompt|hfen_roi|34|-0.070836|[-0.10255, -0.041497]|-0.054265|28|
|harmonic_dc-prompt|anat_heart_psnr_db|34|+1.7869|[0.94156, 2.6362]|+1.1817|28|
|harmonic_dc-prompt|anat_myo_psnr_db|34|+0.53286|[-0.37764, 1.4724]|+0.5031|18|
|harmonic_dc-prompt|anat_lv_psnr_db|34|+2.0302|[1.1181, 2.9293]|+1.8674|28|
|harmonic-prompt|psnr_roi|34|+1.3287|[0.39095, 2.2689]|+1.0516|21|
|harmonic-prompt|psnr_full|34|+0.72593|[-0.51953, 2.0636]|-0.2526|15|
|harmonic-prompt|ssim_roi|34|-0.00020108|[-0.017491, 0.018748]|-0.0097932|16|
|harmonic-prompt|xt_ssim|34|-0.0081641|[-0.030319, 0.019199]|-0.017621|14|
|harmonic-prompt|hfen_roi|34|-0.065097|[-0.096906, -0.035616]|-0.047825|28|
|harmonic-prompt|anat_heart_psnr_db|34|+1.5691|[0.70607, 2.4452]|+0.85876|25|
|harmonic-prompt|anat_myo_psnr_db|34|+0.24885|[-0.68899, 1.2207]|+0.18135|17|
|harmonic-prompt|anat_lv_psnr_db|34|+1.908|[0.98706, 2.8221]|+1.745|28|
|harmonic-prompt|mean_dice_edes|34|+0.022457|[-0.022174, 0.086889]|-0.0046985|15|
|harmonic-prompt|lv_dice_edes|34|+0.020814|[-0.0093394, 0.075636]|-0.0068369|11|
|harmonic-prompt|myo_dice_edes|34|+0.025181|[-0.010759, 0.083081]|-0.0025931|15|
|harmonic-prompt|rv_dice_edes|29|+0.026489|[-0.073392, 0.12648]|+0.0021909|18|
|harmonic-prompt|lv_myo_hd95_mm|34|-1.6947|[-4.4856, -0.019774]|+0|12|
|harmonic-prompt|lv_hd95_mm|34|-1.4948|[-3.9236, -0.02619]|+0|10|
|harmonic-prompt|myo_hd95_mm|34|-1.8946|[-5.2497, 0.18325]|+0|11|
|harmonic-prompt|rv_hd95_mm|29|-0.94377|[-5.92, 4.1226]|-0.0065201|15|
|harmonic-prompt|abs_lv_fac_err_auto_pp|34|-0.34258|[-4.1723, 2.6483]|+1.8448|7|
|harmonic-prompt|abs_lv_fac_err_oracle_pp|34|+3.5173|[-0.20435, 7.3545]|+3.8357|6|

### unseen_by_3h (n=32)

|Сравнение|Метрика|n|Δ|95% ДИ|Медиана Δ|Побед|
|---|---|---:|---:|---|---:|---:|
|harmonic_expected-prompt|psnr_roi|32|+3.994|[3.0129, 4.8891]|+4.4239|28|
|harmonic_expected-prompt|psnr_full|32|+7.9636|[7.0219, 8.8692]|+8.0871|32|
|harmonic_expected-prompt|ssim_roi|32|+0.045045|[0.028607, 0.061915]|+0.047774|27|
|harmonic_expected-prompt|xt_ssim|32|+0.034708|[0.011144, 0.061938]|+0.035129|23|
|harmonic_expected-prompt|hfen_roi|32|-0.084442|[-0.1187, -0.052476]|-0.069213|27|
|harmonic_expected-prompt|anat_heart_psnr_db|32|+2.8293|[1.9823, 3.6297]|+2.9868|27|
|harmonic_expected-prompt|anat_myo_psnr_db|32|+1.8958|[0.93908, 2.8369]|+2.1145|26|
|harmonic_expected-prompt|anat_lv_psnr_db|32|+2.7078|[1.7872, 3.5831]|+3.0198|29|
|fista_expected-prompt|psnr_roi|32|+3.1408|[2.2009, 3.9933]|+3.7479|28|
|fista_expected-prompt|psnr_full|32|+7.0352|[6.086, 7.9551]|+6.6804|32|
|fista_expected-prompt|ssim_roi|32|+0.029587|[0.012796, 0.046034]|+0.035292|26|
|fista_expected-prompt|xt_ssim|32|+0.013969|[-0.010188, 0.041387]|+0.014319|18|
|fista_expected-prompt|hfen_roi|32|-0.068877|[-0.10139, -0.037]|-0.06998|26|
|fista_expected-prompt|anat_heart_psnr_db|32|+2.1009|[1.2865, 2.8965]|+2.2095|27|
|fista_expected-prompt|anat_myo_psnr_db|32|+1.2182|[0.26833, 2.1715]|+1.7692|22|
|fista_expected-prompt|anat_lv_psnr_db|32|+1.9879|[1.104, 2.8597]|+2.391|26|
|harmonic_expected-fista_expected|psnr_roi|32|+0.85316|[0.69442, 1.0402]|+0.76138|32|
|harmonic_expected-fista_expected|psnr_full|32|+0.92848|[0.80103, 1.0749]|+0.80941|32|
|harmonic_expected-fista_expected|ssim_roi|32|+0.015458|[0.013137, 0.017777]|+0.014878|32|
|harmonic_expected-fista_expected|xt_ssim|32|+0.020739|[0.014022, 0.027801]|+0.018181|29|
|harmonic_expected-fista_expected|hfen_roi|32|-0.015566|[-0.022306, -0.0094079]|-0.011925|24|
|harmonic_expected-fista_expected|anat_heart_psnr_db|32|+0.72839|[0.57653, 0.90925]|+0.54705|32|
|harmonic_expected-fista_expected|anat_myo_psnr_db|32|+0.67752|[0.51715, 0.87564]|+0.64652|31|
|harmonic_expected-fista_expected|anat_lv_psnr_db|32|+0.71994|[0.57862, 0.87168]|+0.61282|31|
|harmonic_expected-fista_expected|weak_nmse_contrib|32|-6.3016e-06|[-1.1591e-05, -2.3275e-06]|-1.6459e-06|32|
|harmonic_expected-fista_expected|other_nmse_contrib|32|-0.00012571|[-0.00016529, -9.4233e-05]|-0.00010873|32|
|harmonic_expected-fista_expected|myo_hfen|32|-0.0045336|[-0.013327, 0.0027044]|-0.00060454|16|
|harmonic_expected-fista_expected|myo_nmse_contrib|32|-9.4981e-06|[-1.2971e-05, -6.4168e-06]|-5.7437e-06|31|
|harmonic_expected-fista_expected|nonmyo_nmse_contrib|32|-0.00012251|[-0.00016277, -9.096e-05]|-0.00010183|32|
|harmonic_dc-fista_dc|psnr_roi|32|+0.53922|[0.40438, 0.69138]|+0.45236|31|
|harmonic_dc-fista_dc|psnr_full|32|+0.27835|[0.18893, 0.38489]|+0.16683|31|
|harmonic_dc-fista_dc|ssim_roi|32|+0.016117|[0.013486, 0.018883]|+0.014711|32|
|harmonic_dc-fista_dc|xt_ssim|32|+0.022481|[0.014932, 0.030566]|+0.016826|28|
|harmonic_dc-fista_dc|hfen_roi|32|-0.017966|[-0.024094, -0.012359]|-0.013296|29|
|harmonic_dc-fista_dc|anat_heart_psnr_db|32|+0.62328|[0.49578, 0.77243]|+0.50475|32|
|harmonic_dc-fista_dc|anat_myo_psnr_db|32|+0.7223|[0.59522, 0.84645]|+0.71398|31|
|harmonic_dc-fista_dc|anat_lv_psnr_db|32|+0.59861|[0.47896, 0.72445]|+0.53469|31|
|harmonic_dc-fista_dc|weak_nmse_contrib|32|+6.0866e-06|[-1.801e-07, 1.1659e-05]|+5.077e-06|8|
|harmonic_dc-fista_dc|other_nmse_contrib|32|-0.00012508|[-0.00016698, -9.1857e-05]|-0.00010643|31|
|harmonic_dc-fista_dc|myo_hfen|32|-0.011387|[-0.020633, -0.0042445]|-0.006096|22|
|harmonic_dc-fista_dc|myo_nmse_contrib|32|-1.4066e-05|[-1.8018e-05, -1.0296e-05]|-9.6158e-06|31|
|harmonic_dc-fista_dc|nonmyo_nmse_contrib|32|-0.00010492|[-0.00014766, -7.1457e-05]|-7.093e-05|31|
|harmonic-fista|psnr_roi|32|+0.48038|[0.34915, 0.62686]|+0.38874|31|
|harmonic-fista|psnr_full|32|+0.30204|[0.23597, 0.3838]|+0.22878|32|
|harmonic-fista|ssim_roi|32|+0.015156|[0.012124, 0.018324]|+0.014877|32|
|harmonic-fista|xt_ssim|32|+0.022118|[0.013775, 0.031133]|+0.019728|27|
|harmonic-fista|hfen_roi|32|-0.018996|[-0.025082, -0.013434]|-0.015087|29|
|harmonic-fista|anat_heart_psnr_db|32|+0.62922|[0.5043, 0.774]|+0.5142|32|
|harmonic-fista|anat_myo_psnr_db|32|+0.76191|[0.62947, 0.8911]|+0.74408|31|
|harmonic-fista|anat_lv_psnr_db|32|+0.61003|[0.49086, 0.7355]|+0.55379|31|
|harmonic-fista|weak_nmse_contrib|32|+1.4882e-05|[6.335e-06, 2.3406e-05]|+9.9017e-06|5|
|harmonic-fista|other_nmse_contrib|32|-0.00012984|[-0.00017267, -9.5534e-05]|-0.00010775|31|
|harmonic-fista|myo_hfen|32|-0.014355|[-0.024255, -0.0068933]|-0.0095839|25|
|harmonic-fista|myo_nmse_contrib|32|-1.606e-05|[-2.0528e-05, -1.181e-05]|-1.0532e-05|31|
|harmonic-fista|nonmyo_nmse_contrib|32|-9.8899e-05|[-0.0001427, -6.3635e-05]|-6.0878e-05|28|
|harmonic-fista|sense_psnr_roi|32|+0.90459|[0.74796, 1.0851]|+0.81894|32|
|harmonic-fista|sense_hfen_roi|32|-0.017352|[-0.02398, -0.01127]|-0.013749|28|
|harmonic-fista|sense_xt_ssim|32|+0.024735|[0.016904, 0.03318]|+0.022748|28|
|harmonic-fista|complex_psnr|32|+0.99223|[0.8621, 1.1414]|+0.91706|32|
|harmonic-fista|dynamic_complex_psnr|32|+0.79175|[0.64678, 0.96147]|+0.63382|32|
|harmonic-fista|val_k_res|32|-0.051257|[-0.063029, -0.03997]|-0.046236|32|
|harmonic-fista|train_residual|32|-0.00050241|[-0.00062206, -0.00038222]|-0.00054578|29|
|harmonic-fista|myo_sense_psnr|32|+0.81664|[0.6441, 1.031]|+0.71486|31|
|harmonic-fista|myo_sense_hfen|32|-0.0084461|[-0.018221, -0.00064096]|-0.0018618|18|
|harmonic-fista|mean_dice_edes|32|+0.0049577|[-0.0010294, 0.011979]|-0.0006051|16|
|harmonic-fista|lv_dice_edes|32|+0.0043765|[-0.0021935, 0.013427]|+0.0009115|16|
|harmonic-fista|myo_dice_edes|32|+0.0031028|[-0.0055866, 0.013518]|-0.0059961|14|
|harmonic-fista|rv_dice_edes|27|+0.0025617|[-0.0030157, 0.008703]|+0.0030283|15|
|harmonic-fista|lv_myo_hd95_mm|32|-0.10051|[-0.31407, 0.073649]|+0|9|
|harmonic-fista|lv_hd95_mm|32|-0.006385|[-0.21964, 0.18705]|+0|7|
|harmonic-fista|myo_hd95_mm|32|-0.19464|[-0.4458, 0.0039395]|+0|11|
|harmonic-fista|rv_hd95_mm|27|-0.053728|[-0.31256, 0.22964]|+0|8|
|harmonic-fista|abs_lv_fac_err_auto_pp|32|-1.2537|[-3.9536, 0.60793]|+0.178|15|
|harmonic-fista|abs_lv_fac_err_oracle_pp|32|+2.3646|[-1.595, 7.9939]|+0.83355|11|
|fista-prompt|psnr_roi|32|+0.93877|[-0.010694, 1.8585]|+0.58988|19|
|fista-prompt|psnr_full|32|+0.46458|[-0.75305, 1.8215]|-0.60639|14|
|fista-prompt|ssim_roi|32|-0.013635|[-0.032283, 0.0058885]|-0.01586|14|
|fista-prompt|xt_ssim|32|-0.02919|[-0.053682, 0.00013067]|-0.032301|10|
|fista-prompt|hfen_roi|32|-0.050385|[-0.082485, -0.018789]|-0.041183|26|
|fista-prompt|anat_heart_psnr_db|32|+1.0152|[0.13005, 1.9297]|+0.50958|17|
|fista-prompt|anat_myo_psnr_db|32|-0.46573|[-1.4785, 0.5852]|-0.54892|14|
|fista-prompt|anat_lv_psnr_db|32|+1.259|[0.33799, 2.1832]|+1.2324|21|
|fista-prompt|mean_dice_edes|32|+0.022029|[-0.025709, 0.090527]|-0.0038802|14|
|fista-prompt|lv_dice_edes|32|+0.018826|[-0.015292, 0.078674]|-0.0065746|10|
|fista-prompt|myo_dice_edes|32|+0.024395|[-0.015681, 0.086568]|-0.0021344|13|
|fista-prompt|rv_dice_edes|27|+0.034837|[-0.068072, 0.13749]|+0.01101|16|
|fista-prompt|lv_myo_hd95_mm|32|-1.659|[-4.619, 0.10397]|+0|12|
|fista-prompt|lv_hd95_mm|32|-1.541|[-4.0747, -0.064989]|+0|10|
|fista-prompt|myo_hd95_mm|32|-1.777|[-5.4005, 0.4713]|+0|9|
|fista-prompt|rv_hd95_mm|27|-1.392|[-6.6033, 3.9302]|-0.30203|16|
|fista-prompt|abs_lv_fac_err_auto_pp|32|+0.62266|[-3.9907, 4.9191]|+2.3438|8|
|fista-prompt|abs_lv_fac_err_oracle_pp|32|+1.0642|[-5.635, 7.1921]|+1.7108|11|
|fista_dc-fista|psnr_roi|32|+0.49197|[0.40018, 0.58656]|+0.48832|32|
|fista_dc-fista|psnr_full|32|+1.5072|[1.3286, 1.6673]|+1.7163|32|
|fista_dc-fista|ssim_roi|32|+0.015737|[0.012551, 0.018916]|+0.015786|32|
|fista_dc-fista|xt_ssim|32|+0.01522|[0.011313, 0.019252]|+0.013302|31|
|fista_dc-fista|hfen_roi|32|-0.0068103|[-0.0082044, -0.0054511]|-0.0070508|32|
|fista_dc-fista|anat_heart_psnr_db|32|+0.22846|[0.18085, 0.27717]|+0.19956|32|
|fista_dc-fista|anat_myo_psnr_db|32|+0.33163|[0.24706, 0.41682]|+0.34838|32|
|fista_dc-fista|anat_lv_psnr_db|32|+0.13573|[0.10938, 0.16143]|+0.14405|32|
|fista_dc-fista|weak_nmse_contrib|32|-5.3352e-05|[-7.0555e-05, -3.6959e-05]|-4.3569e-05|31|
|fista_dc-fista|other_nmse_contrib|32|-8.9261e-05|[-0.00010947, -6.9351e-05]|-9.5136e-05|32|
|fista_dc-fista|myo_hfen|32|-0.0068528|[-0.0084684, -0.005331]|-0.0068733|32|
|fista_dc-fista|myo_nmse_contrib|32|-7.1257e-06|[-9.7621e-06, -4.6855e-06]|-3.3033e-06|32|
|fista_dc-fista|nonmyo_nmse_contrib|32|-0.00013549|[-0.0001672, -0.00010295]|-0.00012714|32|
|fista_expected-fista_dc|psnr_roi|32|+1.7101|[1.2764, 2.1638]|+1.4988|31|
|fista_expected-fista_dc|psnr_full|32|+5.0634|[4.111, 5.9951]|+5.8545|31|
|fista_expected-fista_dc|ssim_roi|32|+0.027485|[0.021984, 0.032834]|+0.028798|31|
|fista_expected-fista_dc|xt_ssim|32|+0.02794|[0.021779, 0.034127]|+0.027972|31|
|fista_expected-fista_dc|hfen_roi|32|-0.011681|[-0.013835, -0.0095781]|-0.012707|32|
|fista_expected-fista_dc|anat_heart_psnr_db|32|+0.8572|[0.64252, 1.0716]|+0.75637|31|
|fista_expected-fista_dc|anat_myo_psnr_db|32|+1.3524|[0.8531, 1.8701]|+1.0519|21|
|fista_expected-fista_dc|anat_lv_psnr_db|32|+0.59315|[0.4599, 0.721]|+0.65019|30|
|fista_expected-fista_dc|weak_nmse_contrib|32|-8.6433e-05|[-0.00012032, -5.4143e-05]|-5.5213e-05|28|
|fista_expected-fista_dc|other_nmse_contrib|32|-0.00026318|[-0.00032975, -0.00019641]|-0.00026209|32|
|fista_expected-fista_dc|myo_hfen|32|-0.01854|[-0.024033, -0.014025]|-0.01391|32|
|fista_expected-fista_dc|myo_nmse_contrib|32|-1.9647e-05|[-2.9513e-05, -1.0273e-05]|-6.1792e-06|21|
|fista_expected-fista_dc|nonmyo_nmse_contrib|32|-0.00032996|[-0.00041523, -0.00024258]|-0.00030808|31|
|harmonic_dc-prompt|psnr_roi|32|+1.97|[0.99608, 2.9152]|+1.6616|25|
|harmonic_dc-prompt|psnr_full|32|+2.2501|[1.0891, 3.557]|+1.0893|21|
|harmonic_dc-prompt|ssim_roi|32|+0.01822|[0.00084278, 0.036817]|+0.014999|22|
|harmonic_dc-prompt|xt_ssim|32|+0.0085106|[-0.014508, 0.036323]|+0.0028841|17|
|harmonic_dc-prompt|hfen_roi|32|-0.075161|[-0.10875, -0.043813]|-0.057094|27|
|harmonic_dc-prompt|anat_heart_psnr_db|32|+1.867|[0.96467, 2.7692]|+1.5989|26|
|harmonic_dc-prompt|anat_myo_psnr_db|32|+0.5882|[-0.36412, 1.5835]|+0.55428|17|
|harmonic_dc-prompt|anat_lv_psnr_db|32|+1.9933|[1.0487, 2.9106]|+1.8674|26|
|harmonic-prompt|psnr_roi|32|+1.4192|[0.41271, 2.4074]|+1.0516|20|
|harmonic-prompt|psnr_full|32|+0.76662|[-0.48382, 2.1731]|-0.2526|14|
|harmonic-prompt|ssim_roi|32|+0.0015217|[-0.016909, 0.021504]|-0.0047389|16|
|harmonic-prompt|xt_ssim|32|-0.0070727|[-0.030228, 0.021335]|-0.017621|13|
|harmonic-prompt|hfen_roi|32|-0.069381|[-0.10318, -0.037961]|-0.053453|27|
|harmonic-prompt|anat_heart_psnr_db|32|+1.6444|[0.73487, 2.5764]|+1.2721|23|
|harmonic-prompt|anat_myo_psnr_db|32|+0.29618|[-0.6885, 1.3393]|+0.18135|16|
|harmonic-prompt|anat_lv_psnr_db|32|+1.869|[0.91956, 2.7986]|+1.745|26|
|harmonic-prompt|mean_dice_edes|32|+0.026987|[-0.020899, 0.095907]|-0.0015463|15|
|harmonic-prompt|lv_dice_edes|32|+0.023203|[-0.0087494, 0.081437]|-0.0068369|11|
|harmonic-prompt|myo_dice_edes|32|+0.027498|[-0.0099482, 0.089025]|-0.0025931|14|
|harmonic-prompt|rv_dice_edes|27|+0.037398|[-0.066274, 0.14321]|+0.0021909|17|
|harmonic-prompt|lv_myo_hd95_mm|32|-1.7595|[-4.7069, -0.0022096]|+0|11|
|harmonic-prompt|lv_hd95_mm|32|-1.5474|[-4.1336, -0.00095828]|+0|9|
|harmonic-prompt|myo_hd95_mm|32|-1.9717|[-5.5299, 0.21724]|+0|10|
|harmonic-prompt|rv_hd95_mm|27|-1.4457|[-6.762, 3.9261]|-0.0065201|14|
|harmonic-prompt|abs_lv_fac_err_auto_pp|32|-0.63099|[-4.6644, 2.5115]|+1.8448|7|
|harmonic-prompt|abs_lv_fac_err_oracle_pp|32|+3.4288|[-0.64339, 7.4048]|+3.8357|6|

### pilot (n=2)

|Сравнение|Метрика|n|Δ|95% ДИ|Медиана Δ|Побед|
|---|---|---:|---:|---|---:|---:|
|harmonic_expected-prompt|psnr_roi|2|+3.7966|—|+3.7966|2|
|harmonic_expected-prompt|psnr_full|2|+7.7907|—|+7.7907|2|
|harmonic_expected-prompt|ssim_roi|2|+0.035901|—|+0.035901|2|
|harmonic_expected-prompt|xt_ssim|2|+0.017477|—|+0.017477|2|
|harmonic_expected-prompt|hfen_roi|2|-0.075852|—|-0.075852|2|
|harmonic_expected-prompt|anat_heart_psnr_db|2|+2.9094|—|+2.9094|2|
|harmonic_expected-prompt|anat_myo_psnr_db|2|+2.9394|—|+2.9394|2|
|harmonic_expected-prompt|anat_lv_psnr_db|2|+2.8449|—|+2.8449|2|
|fista_expected-prompt|psnr_roi|2|+3.3231|—|+3.3231|2|
|fista_expected-prompt|psnr_full|2|+6.9322|—|+6.9322|2|
|fista_expected-prompt|ssim_roi|2|+0.025724|—|+0.025724|2|
|fista_expected-prompt|xt_ssim|2|+0.0098384|—|+0.0098384|2|
|fista_expected-prompt|hfen_roi|2|-0.077405|—|-0.077405|2|
|fista_expected-prompt|anat_heart_psnr_db|2|+2.4502|—|+2.4502|2|
|fista_expected-prompt|anat_myo_psnr_db|2|+2.5407|—|+2.5407|2|
|fista_expected-prompt|anat_lv_psnr_db|2|+2.3663|—|+2.3663|2|
|harmonic_expected-fista_expected|psnr_roi|2|+0.47349|—|+0.47349|2|
|harmonic_expected-fista_expected|psnr_full|2|+0.85852|—|+0.85852|2|
|harmonic_expected-fista_expected|ssim_roi|2|+0.010177|—|+0.010177|2|
|harmonic_expected-fista_expected|xt_ssim|2|+0.0076389|—|+0.0076389|1|
|harmonic_expected-fista_expected|hfen_roi|2|+0.0015524|—|+0.0015524|1|
|harmonic_expected-fista_expected|anat_heart_psnr_db|2|+0.45922|—|+0.45922|2|
|harmonic_expected-fista_expected|anat_myo_psnr_db|2|+0.3987|—|+0.3987|2|
|harmonic_expected-fista_expected|anat_lv_psnr_db|2|+0.47854|—|+0.47854|2|
|harmonic_expected-fista_expected|weak_nmse_contrib|2|-8.2969e-07|—|-8.2969e-07|2|
|harmonic_expected-fista_expected|other_nmse_contrib|2|-4.7727e-05|—|-4.7727e-05|2|
|harmonic_expected-fista_expected|myo_hfen|2|+0.0089849|—|+0.0089849|0|
|harmonic_expected-fista_expected|myo_nmse_contrib|2|-3.8636e-06|—|-3.8636e-06|2|
|harmonic_expected-fista_expected|nonmyo_nmse_contrib|2|-4.4693e-05|—|-4.4693e-05|2|
|harmonic_dc-fista_dc|psnr_roi|2|+0.28059|—|+0.28059|2|
|harmonic_dc-fista_dc|psnr_full|2|+0.3094|—|+0.3094|2|
|harmonic_dc-fista_dc|ssim_roi|2|+0.011702|—|+0.011702|2|
|harmonic_dc-fista_dc|xt_ssim|2|+0.01049|—|+0.01049|1|
|harmonic_dc-fista_dc|hfen_roi|2|-0.0025248|—|-0.0025248|1|
|harmonic_dc-fista_dc|anat_heart_psnr_db|2|+0.39678|—|+0.39678|2|
|harmonic_dc-fista_dc|anat_myo_psnr_db|2|+0.74898|—|+0.74898|2|
|harmonic_dc-fista_dc|anat_lv_psnr_db|2|+0.34938|—|+0.34938|2|
|harmonic_dc-fista_dc|weak_nmse_contrib|2|+4.7702e-07|—|+4.7702e-07|1|
|harmonic_dc-fista_dc|other_nmse_contrib|2|-4.6437e-05|—|-4.6437e-05|2|
|harmonic_dc-fista_dc|myo_hfen|2|+0.0038221|—|+0.0038221|0|
|harmonic_dc-fista_dc|myo_nmse_contrib|2|-8.1236e-06|—|-8.1236e-06|2|
|harmonic_dc-fista_dc|nonmyo_nmse_contrib|2|-3.7836e-05|—|-3.7836e-05|2|
|harmonic-fista|psnr_roi|2|+0.2927|—|+0.2927|2|
|harmonic-fista|psnr_full|2|+0.29511|—|+0.29511|2|
|harmonic-fista|ssim_roi|2|+0.0127|—|+0.0127|2|
|harmonic-fista|xt_ssim|2|+0.011369|—|+0.011369|1|
|harmonic-fista|hfen_roi|2|-0.0054467|—|-0.0054467|2|
|harmonic-fista|anat_heart_psnr_db|2|+0.43273|—|+0.43273|2|
|harmonic-fista|anat_myo_psnr_db|2|+0.85396|—|+0.85396|2|
|harmonic-fista|anat_lv_psnr_db|2|+0.39019|—|+0.39019|2|
|harmonic-fista|weak_nmse_contrib|2|-3.5629e-08|—|-3.5629e-08|1|
|harmonic-fista|other_nmse_contrib|2|-5.3013e-05|—|-5.3013e-05|2|
|harmonic-fista|myo_hfen|2|-0.00091691|—|-0.00091691|2|
|harmonic-fista|myo_nmse_contrib|2|-9.9262e-06|—|-9.9262e-06|2|
|harmonic-fista|nonmyo_nmse_contrib|2|-4.3122e-05|—|-4.3122e-05|1|
|harmonic-fista|sense_psnr_roi|2|+0.53547|—|+0.53547|2|
|harmonic-fista|sense_hfen_roi|2|-0.0025272|—|-0.0025272|1|
|harmonic-fista|sense_xt_ssim|2|+0.010828|—|+0.010828|1|
|harmonic-fista|complex_psnr|2|+0.77039|—|+0.77039|2|
|harmonic-fista|dynamic_complex_psnr|2|+0.39711|—|+0.39711|2|
|harmonic-fista|val_k_res|2|-0.039392|—|-0.039392|2|
|harmonic-fista|train_residual|2|-0.00061172|—|-0.00061172|2|
|harmonic-fista|myo_sense_psnr|2|+0.59131|—|+0.59131|2|
|harmonic-fista|myo_sense_hfen|2|+0.0041023|—|+0.0041023|0|
|harmonic-fista|mean_dice_edes|2|+0.0082477|—|+0.0082477|1|
|harmonic-fista|lv_dice_edes|2|-0.000612|—|-0.000612|1|
|harmonic-fista|myo_dice_edes|2|+0.016331|—|+0.016331|1|
|harmonic-fista|rv_dice_edes|1|-0.0055158|—|-0.0055158|0|
|harmonic-fista|lv_myo_hd95_mm|2|+0.002842|—|+0.002842|1|
|harmonic-fista|lv_hd95_mm|2|+0.03055|—|+0.03055|0|
|harmonic-fista|myo_hd95_mm|2|-0.024866|—|-0.024866|1|
|harmonic-fista|rv_hd95_mm|1|+0.39223|—|+0.39223|0|
|harmonic-fista|abs_lv_fac_err_auto_pp|2|+1.4619|—|+1.4619|0|
|harmonic-fista|abs_lv_fac_err_oracle_pp|2|+1.203|—|+1.203|0|
|fista-prompt|psnr_roi|2|+0.89164|—|+0.89164|2|
|fista-prompt|psnr_full|2|+1.3873|—|+1.3873|2|
|fista-prompt|ssim_roi|2|-0.019281|—|-0.019281|0|
|fista-prompt|xt_ssim|2|-0.056851|—|-0.056851|0|
|fista-prompt|hfen_roi|2|-0.055519|—|-0.055519|2|
|fista-prompt|anat_heart_psnr_db|2|+1.3989|—|+1.3989|2|
|fista-prompt|anat_myo_psnr_db|2|+1.6463|—|+1.6463|2|
|fista-prompt|anat_lv_psnr_db|2|+1.6034|—|+1.6034|1|
|fista-prompt|mean_dice_edes|2|-0.032645|—|-0.032645|1|
|fista-prompt|lv_dice_edes|2|-0.016074|—|-0.016074|0|
|fista-prompt|myo_dice_edes|2|-0.048454|—|-0.048454|1|
|fista-prompt|rv_dice_edes|1|+0.0062009|—|+0.0062009|1|
|fista-prompt|lv_myo_hd95_mm|2|-0.49828|—|-0.49828|1|
|fista-prompt|lv_hd95_mm|2|-0.71489|—|-0.71489|1|
|fista-prompt|myo_hd95_mm|2|-0.28167|—|-0.28167|1|
|fista-prompt|rv_hd95_mm|1|-0.10449|—|-0.10449|1|
|fista-prompt|abs_lv_fac_err_auto_pp|2|+6.4279|—|+6.4279|0|
|fista-prompt|abs_lv_fac_err_oracle_pp|2|+6.815|—|+6.815|0|
|fista_dc-fista|psnr_roi|2|+0.60419|—|+0.60419|2|
|fista_dc-fista|psnr_full|2|+1.3198|—|+1.3198|2|
|fista_dc-fista|ssim_roi|2|+0.016905|—|+0.016905|2|
|fista_dc-fista|xt_ssim|2|+0.024592|—|+0.024592|2|
|fista_dc-fista|hfen_roi|2|-0.010456|—|-0.010456|2|
|fista_dc-fista|anat_heart_psnr_db|2|+0.31563|—|+0.31563|2|
|fista_dc-fista|anat_myo_psnr_db|2|+0.33492|—|+0.33492|2|
|fista_dc-fista|anat_lv_psnr_db|2|+0.21767|—|+0.21767|2|
|fista_dc-fista|weak_nmse_contrib|2|-3.2159e-05|—|-3.2159e-05|2|
|fista_dc-fista|other_nmse_contrib|2|-5.63e-05|—|-5.63e-05|2|
|fista_dc-fista|myo_hfen|2|-0.0099398|—|-0.0099398|2|
|fista_dc-fista|myo_nmse_contrib|2|-4.1013e-06|—|-4.1013e-06|2|
|fista_dc-fista|nonmyo_nmse_contrib|2|-8.4359e-05|—|-8.4359e-05|2|
|fista_expected-fista_dc|psnr_roi|2|+1.8273|—|+1.8273|2|
|fista_expected-fista_dc|psnr_full|2|+4.2251|—|+4.2251|2|
|fista_expected-fista_dc|ssim_roi|2|+0.0281|—|+0.0281|2|
|fista_expected-fista_dc|xt_ssim|2|+0.042098|—|+0.042098|2|
|fista_expected-fista_dc|hfen_roi|2|-0.01143|—|-0.01143|2|
|fista_expected-fista_dc|anat_heart_psnr_db|2|+0.73565|—|+0.73565|2|
|fista_expected-fista_dc|anat_myo_psnr_db|2|+0.55946|—|+0.55946|1|
|fista_expected-fista_dc|anat_lv_psnr_db|2|+0.54531|—|+0.54531|2|
|fista_expected-fista_dc|weak_nmse_contrib|2|-5.357e-05|—|-5.357e-05|2|
|fista_expected-fista_dc|other_nmse_contrib|2|-0.00012714|—|-0.00012714|2|
|fista_expected-fista_dc|myo_hfen|2|-0.010613|—|-0.010613|1|
|fista_expected-fista_dc|myo_nmse_contrib|2|-4.8834e-06|—|-4.8834e-06|1|
|fista_expected-fista_dc|nonmyo_nmse_contrib|2|-0.00017582|—|-0.00017582|2|
|harmonic_dc-prompt|psnr_roi|2|+1.7764|—|+1.7764|2|
|harmonic_dc-prompt|psnr_full|2|+3.0165|—|+3.0165|2|
|harmonic_dc-prompt|ssim_roi|2|+0.0093263|—|+0.0093263|2|
|harmonic_dc-prompt|xt_ssim|2|-0.02177|—|-0.02177|1|
|harmonic_dc-prompt|hfen_roi|2|-0.068499|—|-0.068499|2|
|harmonic_dc-prompt|anat_heart_psnr_db|2|+2.1113|—|+2.1113|2|
|harmonic_dc-prompt|anat_myo_psnr_db|2|+2.7302|—|+2.7302|2|
|harmonic_dc-prompt|anat_lv_psnr_db|2|+2.1704|—|+2.1704|2|
|harmonic-prompt|psnr_roi|2|+1.1843|—|+1.1843|2|
|harmonic-prompt|psnr_full|2|+1.6824|—|+1.6824|2|
|harmonic-prompt|ssim_roi|2|-0.0065806|—|-0.0065806|1|
|harmonic-prompt|xt_ssim|2|-0.045482|—|-0.045482|0|
|harmonic-prompt|hfen_roi|2|-0.060966|—|-0.060966|2|
|harmonic-prompt|anat_heart_psnr_db|2|+1.8316|—|+1.8316|2|
|harmonic-prompt|anat_myo_psnr_db|2|+2.5003|—|+2.5003|2|
|harmonic-prompt|anat_lv_psnr_db|2|+1.9935|—|+1.9935|2|
|harmonic-prompt|mean_dice_edes|2|-0.024397|—|-0.024397|1|
|harmonic-prompt|lv_dice_edes|2|-0.016686|—|-0.016686|0|
|harmonic-prompt|myo_dice_edes|2|-0.032124|—|-0.032124|1|
|harmonic-prompt|rv_dice_edes|1|+0.00068506|—|+0.00068506|1|
|harmonic-prompt|lv_myo_hd95_mm|2|-0.49544|—|-0.49544|1|
|harmonic-prompt|lv_hd95_mm|2|-0.68434|—|-0.68434|1|
|harmonic-prompt|myo_hd95_mm|2|-0.30653|—|-0.30653|1|
|harmonic-prompt|rv_hd95_mm|1|+0.28774|—|+0.28774|0|
|harmonic-prompt|abs_lv_fac_err_auto_pp|2|+7.8898|—|+7.8898|0|
|harmonic-prompt|abs_lv_fac_err_oracle_pp|2|+8.0181|—|+8.0181|0|

### check (n=2)

|Сравнение|Метрика|n|Δ|95% ДИ|Медиана Δ|Побед|
|---|---|---:|---:|---|---:|---:|
|harmonic_expected-prompt|psnr_roi|2|+1.8527|—|+1.8527|2|
|harmonic_expected-prompt|psnr_full|2|+5.0314|—|+5.0314|2|
|harmonic_expected-prompt|ssim_roi|2|+0.0067608|—|+0.0067608|1|
|harmonic_expected-prompt|xt_ssim|2|+0.013962|—|+0.013962|1|
|harmonic_expected-prompt|hfen_roi|2|-0.0038744|—|-0.0038744|1|
|harmonic_expected-prompt|anat_heart_psnr_db|2|+1.1425|—|+1.1425|2|
|harmonic_expected-prompt|anat_myo_psnr_db|2|-0.21131|—|-0.21131|1|
|harmonic_expected-prompt|anat_lv_psnr_db|2|+3.2543|—|+3.2543|2|
|fista_expected-prompt|psnr_roi|2|+1.0136|—|+1.0136|2|
|fista_expected-prompt|psnr_full|2|+4.143|—|+4.143|2|
|fista_expected-prompt|ssim_roi|2|-0.016878|—|-0.016878|1|
|fista_expected-prompt|xt_ssim|2|-0.011873|—|-0.011873|1|
|fista_expected-prompt|hfen_roi|2|+0.018198|—|+0.018198|1|
|fista_expected-prompt|anat_heart_psnr_db|2|+0.34801|—|+0.34801|1|
|fista_expected-prompt|anat_myo_psnr_db|2|-0.71411|—|-0.71411|0|
|fista_expected-prompt|anat_lv_psnr_db|2|+2.5178|—|+2.5178|2|
|harmonic_expected-fista_expected|psnr_roi|2|+0.83914|—|+0.83914|2|
|harmonic_expected-fista_expected|psnr_full|2|+0.8884|—|+0.8884|2|
|harmonic_expected-fista_expected|ssim_roi|2|+0.023638|—|+0.023638|2|
|harmonic_expected-fista_expected|xt_ssim|2|+0.025835|—|+0.025835|2|
|harmonic_expected-fista_expected|hfen_roi|2|-0.022072|—|-0.022072|2|
|harmonic_expected-fista_expected|anat_heart_psnr_db|2|+0.79454|—|+0.79454|2|
|harmonic_expected-fista_expected|anat_myo_psnr_db|2|+0.5028|—|+0.5028|2|
|harmonic_expected-fista_expected|anat_lv_psnr_db|2|+0.73651|—|+0.73651|2|
|harmonic_expected-fista_expected|weak_nmse_contrib|2|-2.2122e-06|—|-2.2122e-06|2|
|harmonic_expected-fista_expected|other_nmse_contrib|2|-0.0006431|—|-0.0006431|2|
|harmonic_expected-fista_expected|myo_hfen|2|+0.0053808|—|+0.0053808|1|
|harmonic_expected-fista_expected|myo_nmse_contrib|2|-1.7374e-05|—|-1.7374e-05|2|
|harmonic_expected-fista_expected|nonmyo_nmse_contrib|2|-0.00062794|—|-0.00062794|2|
|harmonic_dc-fista_dc|psnr_roi|2|+0.61641|—|+0.61641|2|
|harmonic_dc-fista_dc|psnr_full|2|+0.5256|—|+0.5256|2|
|harmonic_dc-fista_dc|ssim_roi|2|+0.024501|—|+0.024501|2|
|harmonic_dc-fista_dc|xt_ssim|2|+0.025559|—|+0.025559|2|
|harmonic_dc-fista_dc|hfen_roi|2|-0.026648|—|-0.026648|2|
|harmonic_dc-fista_dc|anat_heart_psnr_db|2|+0.74514|—|+0.74514|2|
|harmonic_dc-fista_dc|anat_myo_psnr_db|2|+0.70913|—|+0.70913|2|
|harmonic_dc-fista_dc|anat_lv_psnr_db|2|+0.64121|—|+0.64121|2|
|harmonic_dc-fista_dc|weak_nmse_contrib|2|+1.5513e-05|—|+1.5513e-05|0|
|harmonic_dc-fista_dc|other_nmse_contrib|2|-0.00065767|—|-0.00065767|2|
|harmonic_dc-fista_dc|myo_hfen|2|+0.00023741|—|+0.00023741|1|
|harmonic_dc-fista_dc|myo_nmse_contrib|2|-2.6708e-05|—|-2.6708e-05|2|
|harmonic_dc-fista_dc|nonmyo_nmse_contrib|2|-0.00061545|—|-0.00061545|2|
|harmonic-fista|psnr_roi|2|+0.59613|—|+0.59613|2|
|harmonic-fista|psnr_full|2|+0.55469|—|+0.55469|2|
|harmonic-fista|ssim_roi|2|+0.02447|—|+0.02447|2|
|harmonic-fista|xt_ssim|2|+0.02488|—|+0.02488|2|
|harmonic-fista|hfen_roi|2|-0.028203|—|-0.028203|2|
|harmonic-fista|anat_heart_psnr_db|2|+0.75369|—|+0.75369|2|
|harmonic-fista|anat_myo_psnr_db|2|+0.74985|—|+0.74985|2|
|harmonic-fista|anat_lv_psnr_db|2|+0.66759|—|+0.66759|2|
|harmonic-fista|weak_nmse_contrib|2|+2.3963e-05|—|+2.3963e-05|0|
|harmonic-fista|other_nmse_contrib|2|-0.00067203|—|-0.00067203|2|
|harmonic-fista|myo_hfen|2|-0.001682|—|-0.001682|2|
|harmonic-fista|myo_nmse_contrib|2|-2.9843e-05|—|-2.9843e-05|2|
|harmonic-fista|nonmyo_nmse_contrib|2|-0.00061822|—|-0.00061822|2|
|harmonic-fista|sense_psnr_roi|2|+0.88006|—|+0.88006|2|
|harmonic-fista|sense_hfen_roi|2|-0.023854|—|-0.023854|2|
|harmonic-fista|sense_xt_ssim|2|+0.032299|—|+0.032299|2|
|harmonic-fista|complex_psnr|2|+0.93325|—|+0.93325|2|
|harmonic-fista|dynamic_complex_psnr|2|+0.75278|—|+0.75278|2|
|harmonic-fista|val_k_res|2|-0.010216|—|-0.010216|2|
|harmonic-fista|train_residual|2|-0.0010888|—|-0.0010888|2|
|harmonic-fista|myo_sense_psnr|2|+0.58576|—|+0.58576|2|
|harmonic-fista|myo_sense_hfen|2|+0.0039089|—|+0.0039089|1|
|harmonic-fista|mean_dice_edes|2|-0.00034175|—|-0.00034175|1|
|harmonic-fista|lv_dice_edes|2|+0.0019763|—|+0.0019763|1|
|harmonic-fista|myo_dice_edes|2|-0.0055259|—|-0.0055259|1|
|harmonic-fista|rv_dice_edes|2|+0.0025244|—|+0.0025244|2|
|harmonic-fista|lv_myo_hd95_mm|2|+0.024816|—|+0.024816|0|
|harmonic-fista|lv_hd95_mm|2|+0|—|+0|0|
|harmonic-fista|myo_hd95_mm|2|+0.049632|—|+0.049632|0|
|harmonic-fista|rv_hd95_mm|2|-0.20355|—|-0.20355|1|
|harmonic-fista|abs_lv_fac_err_auto_pp|2|+0.1846|—|+0.1846|1|
|harmonic-fista|abs_lv_fac_err_oracle_pp|2|+0.40307|—|+0.40307|1|
|fista-prompt|psnr_roi|2|-0.71504|—|-0.71504|1|
|fista-prompt|psnr_full|2|-0.47979|—|-0.47979|1|
|fista-prompt|ssim_roi|2|-0.052236|—|-0.052236|0|
|fista-prompt|xt_ssim|2|-0.050505|—|-0.050505|1|
|fista-prompt|hfen_roi|2|+0.031652|—|+0.031652|1|
|fista-prompt|anat_heart_psnr_db|2|-0.389|—|-0.389|0|
|fista-prompt|anat_myo_psnr_db|2|-1.2582|—|-1.2582|1|
|fista-prompt|anat_lv_psnr_db|2|+1.8642|—|+1.8642|1|
|fista-prompt|mean_dice_edes|2|-0.049685|—|-0.049685|0|
|fista-prompt|lv_dice_edes|2|-0.01938|—|-0.01938|0|
|fista-prompt|myo_dice_edes|2|-0.0063719|—|-0.0063719|1|
|fista-prompt|rv_dice_edes|2|-0.1233|—|-0.1233|1|
|fista-prompt|lv_myo_hd95_mm|2|-0.68248|—|-0.68248|1|
|fista-prompt|lv_hd95_mm|2|-0.65353|—|-0.65353|1|
|fista-prompt|myo_hd95_mm|2|-0.71144|—|-0.71144|1|
|fista-prompt|rv_hd95_mm|2|+6.0358|—|+6.0358|1|
|fista-prompt|abs_lv_fac_err_auto_pp|2|+4.0873|—|+4.0873|0|
|fista-prompt|abs_lv_fac_err_oracle_pp|2|+4.5309|—|+4.5309|0|
|fista_dc-fista|psnr_roi|2|+0.3579|—|+0.3579|2|
|fista_dc-fista|psnr_full|2|+1.0343|—|+1.0343|2|
|fista_dc-fista|ssim_roi|2|+0.012877|—|+0.012877|2|
|fista_dc-fista|xt_ssim|2|+0.014295|—|+0.014295|2|
|fista_dc-fista|hfen_roi|2|-0.0066386|—|-0.0066386|2|
|fista_dc-fista|anat_heart_psnr_db|2|+0.15079|—|+0.15079|2|
|fista_dc-fista|anat_myo_psnr_db|2|+0.19654|—|+0.19654|1|
|fista_dc-fista|anat_lv_psnr_db|2|+0.11509|—|+0.11509|2|
|fista_dc-fista|weak_nmse_contrib|2|-6.983e-05|—|-6.983e-05|2|
|fista_dc-fista|other_nmse_contrib|2|-0.00013183|—|-0.00013183|2|
|fista_dc-fista|myo_hfen|2|-0.0049698|—|-0.0049698|2|
|fista_dc-fista|myo_nmse_contrib|2|-8.4318e-06|—|-8.4318e-06|1|
|fista_dc-fista|nonmyo_nmse_contrib|2|-0.00019323|—|-0.00019323|2|
|fista_expected-fista_dc|psnr_roi|2|+1.3707|—|+1.3707|2|
|fista_expected-fista_dc|psnr_full|2|+3.5885|—|+3.5885|2|
|fista_expected-fista_dc|ssim_roi|2|+0.022482|—|+0.022482|2|
|fista_expected-fista_dc|xt_ssim|2|+0.024338|—|+0.024338|2|
|fista_expected-fista_dc|hfen_roi|2|-0.0068155|—|-0.0068155|2|
|fista_expected-fista_dc|anat_heart_psnr_db|2|+0.58622|—|+0.58622|2|
|fista_expected-fista_dc|anat_myo_psnr_db|2|+0.34757|—|+0.34757|1|
|fista_expected-fista_dc|anat_lv_psnr_db|2|+0.53848|—|+0.53848|1|
|fista_expected-fista_dc|weak_nmse_contrib|2|-0.00014393|—|-0.00014393|2|
|fista_expected-fista_dc|other_nmse_contrib|2|-0.00041489|—|-0.00041489|2|
|fista_expected-fista_dc|myo_hfen|2|-0.0092381|—|-0.0092381|2|
|fista_expected-fista_dc|myo_nmse_contrib|2|-1.353e-05|—|-1.353e-05|1|
|fista_expected-fista_dc|nonmyo_nmse_contrib|2|-0.00054529|—|-0.00054529|2|
|harmonic_dc-prompt|psnr_roi|2|+0.25927|—|+0.25927|1|
|harmonic_dc-prompt|psnr_full|2|+1.0801|—|+1.0801|1|
|harmonic_dc-prompt|ssim_roi|2|-0.014858|—|-0.014858|0|
|harmonic_dc-prompt|xt_ssim|2|-0.010651|—|-0.010651|1|
|harmonic_dc-prompt|hfen_roi|2|-0.0016348|—|-0.0016348|1|
|harmonic_dc-prompt|anat_heart_psnr_db|2|+0.50693|—|+0.50693|2|
|harmonic_dc-prompt|anat_myo_psnr_db|2|-0.35256|—|-0.35256|1|
|harmonic_dc-prompt|anat_lv_psnr_db|2|+2.6205|—|+2.6205|2|
|harmonic-prompt|psnr_roi|2|-0.1189|—|-0.1189|1|
|harmonic-prompt|psnr_full|2|+0.074908|—|+0.074908|1|
|harmonic-prompt|ssim_roi|2|-0.027766|—|-0.027766|0|
|harmonic-prompt|xt_ssim|2|-0.025626|—|-0.025626|1|
|harmonic-prompt|hfen_roi|2|+0.0034492|—|+0.0034492|1|
|harmonic-prompt|anat_heart_psnr_db|2|+0.36469|—|+0.36469|2|
|harmonic-prompt|anat_myo_psnr_db|2|-0.50837|—|-0.50837|1|
|harmonic-prompt|anat_lv_psnr_db|2|+2.5318|—|+2.5318|2|
|harmonic-prompt|mean_dice_edes|2|-0.050027|—|-0.050027|0|
|harmonic-prompt|lv_dice_edes|2|-0.017403|—|-0.017403|0|
|harmonic-prompt|myo_dice_edes|2|-0.011898|—|-0.011898|1|
|harmonic-prompt|rv_dice_edes|2|-0.12078|—|-0.12078|1|
|harmonic-prompt|lv_myo_hd95_mm|2|-0.65767|—|-0.65767|1|
|harmonic-prompt|lv_hd95_mm|2|-0.65353|—|-0.65353|1|
|harmonic-prompt|myo_hd95_mm|2|-0.66181|—|-0.66181|1|
|harmonic-prompt|rv_hd95_mm|2|+5.8323|—|+5.8323|1|
|harmonic-prompt|abs_lv_fac_err_auto_pp|2|+4.2719|—|+4.2719|0|
|harmonic-prompt|abs_lv_fac_err_oracle_pp|2|+4.934|—|+4.934|0|

### 0.55T (n=14)

|Сравнение|Метрика|n|Δ|95% ДИ|Медиана Δ|Побед|
|---|---|---:|---:|---|---:|---:|
|harmonic_expected-prompt|psnr_roi|14|+3.8353|[2.765, 4.8806]|+3.8137|13|
|harmonic_expected-prompt|psnr_full|14|+6.6063|[5.9487, 7.2554]|+6.7085|14|
|harmonic_expected-prompt|ssim_roi|14|+0.034155|[0.016566, 0.050709]|+0.03567|12|
|harmonic_expected-prompt|xt_ssim|14|+0.012381|[-0.0033474, 0.028241]|+0.012941|8|
|harmonic_expected-prompt|hfen_roi|14|-0.051262|[-0.078161, -0.023694]|-0.049086|12|
|harmonic_expected-prompt|anat_heart_psnr_db|14|+2.4385|[1.5108, 3.3151]|+2.3978|12|
|harmonic_expected-prompt|anat_myo_psnr_db|14|+1.601|[0.22256, 2.9718]|+0.95248|10|
|harmonic_expected-prompt|anat_lv_psnr_db|14|+2.2257|[1.4752, 2.9451]|+2.569|13|
|fista_expected-prompt|psnr_roi|14|+3.0705|[2.0677, 4.0307]|+2.9943|13|
|fista_expected-prompt|psnr_full|14|+5.7784|[5.1523, 6.3827]|+6.0321|14|
|fista_expected-prompt|ssim_roi|14|+0.017716|[-0.0003212, 0.034272]|+0.016565|11|
|fista_expected-prompt|xt_ssim|14|-0.020682|[-0.03974, -0.0012716]|-0.024471|4|
|fista_expected-prompt|hfen_roi|14|-0.047045|[-0.074418, -0.018331]|-0.04577|12|
|fista_expected-prompt|anat_heart_psnr_db|14|+1.713|[0.82774, 2.5828]|+1.5007|12|
|fista_expected-prompt|anat_myo_psnr_db|14|+0.79911|[-0.57111, 2.197]|+0.077405|7|
|fista_expected-prompt|anat_lv_psnr_db|14|+1.3927|[0.69047, 2.1005]|+1.0323|12|
|harmonic_expected-fista_expected|psnr_roi|14|+0.76477|[0.60672, 0.95306]|+0.7513|14|
|harmonic_expected-fista_expected|psnr_full|14|+0.82783|[0.73758, 0.91933]|+0.78994|14|
|harmonic_expected-fista_expected|ssim_roi|14|+0.016438|[0.013773, 0.019105]|+0.015781|14|
|harmonic_expected-fista_expected|xt_ssim|14|+0.033062|[0.023598, 0.04332]|+0.027878|14|
|harmonic_expected-fista_expected|hfen_roi|14|-0.0042169|[-0.0095053, 0.00060342]|-0.0024873|10|
|harmonic_expected-fista_expected|anat_heart_psnr_db|14|+0.72547|[0.52724, 0.98305]|+0.62945|14|
|harmonic_expected-fista_expected|anat_myo_psnr_db|14|+0.80193|[0.54018, 1.1742]|+0.64652|14|
|harmonic_expected-fista_expected|anat_lv_psnr_db|14|+0.83302|[0.6413, 1.0615]|+0.72759|14|
|harmonic_expected-fista_expected|weak_nmse_contrib|14|-1.6709e-06|[-2.2844e-06, -1.0681e-06]|-1.85e-06|14|
|harmonic_expected-fista_expected|other_nmse_contrib|14|-0.00012411|[-0.00016046, -9.2637e-05]|-0.00011144|14|
|harmonic_expected-fista_expected|myo_hfen|14|+0.0010863|[-0.014256, 0.012066]|+0.0096291|4|
|harmonic_expected-fista_expected|myo_nmse_contrib|14|-1.0833e-05|[-1.5376e-05, -6.8138e-06]|-8.0846e-06|14|
|harmonic_expected-fista_expected|nonmyo_nmse_contrib|14|-0.00011494|[-0.00014734, -8.6985e-05]|-0.00010559|14|
|harmonic_dc-fista_dc|psnr_roi|14|+0.41106|[0.28915, 0.54487]|+0.31314|14|
|harmonic_dc-fista_dc|psnr_full|14|+0.12869|[0.099404, 0.16215]|+0.11273|14|
|harmonic_dc-fista_dc|ssim_roi|14|+0.019353|[0.016083, 0.02288]|+0.017864|14|
|harmonic_dc-fista_dc|xt_ssim|14|+0.036883|[0.026369, 0.048624]|+0.031546|14|
|harmonic_dc-fista_dc|hfen_roi|14|-0.0096434|[-0.014843, -0.0049791]|-0.0083257|13|
|harmonic_dc-fista_dc|anat_heart_psnr_db|14|+0.57904|[0.45547, 0.72865]|+0.52758|14|
|harmonic_dc-fista_dc|anat_myo_psnr_db|14|+0.92715|[0.78394, 1.0723]|+0.94828|14|
|harmonic_dc-fista_dc|anat_lv_psnr_db|14|+0.60676|[0.45588, 0.78887]|+0.51247|14|
|harmonic_dc-fista_dc|weak_nmse_contrib|14|+1.829e-05|[1.186e-05, 2.437e-05]|+2.1232e-05|1|
|harmonic_dc-fista_dc|other_nmse_contrib|14|-0.00012564|[-0.00016134, -9.4621e-05]|-0.00011551|14|
|harmonic_dc-fista_dc|myo_hfen|14|-0.01104|[-0.027924, -0.00011179]|-0.0047978|8|
|harmonic_dc-fista_dc|myo_nmse_contrib|14|-2.12e-05|[-2.712e-05, -1.5161e-05]|-2.1881e-05|14|
|harmonic_dc-fista_dc|nonmyo_nmse_contrib|14|-8.6152e-05|[-0.00011771, -5.8478e-05]|-7.1709e-05|14|
|harmonic-fista|psnr_roi|14|+0.35783|[0.2286, 0.49712]|+0.25715|14|
|harmonic-fista|psnr_full|14|+0.21376|[0.18005, 0.24585]|+0.22102|14|
|harmonic-fista|ssim_roi|14|+0.019061|[0.01524, 0.023076]|+0.017047|14|
|harmonic-fista|xt_ssim|14|+0.03761|[0.025386, 0.051176]|+0.032671|14|
|harmonic-fista|hfen_roi|14|-0.011323|[-0.016575, -0.0064854]|-0.009875|13|
|harmonic-fista|anat_heart_psnr_db|14|+0.59118|[0.47046, 0.73852]|+0.53171|14|
|harmonic-fista|anat_myo_psnr_db|14|+0.99818|[0.84952, 1.1479]|+1.0147|14|
|harmonic-fista|anat_lv_psnr_db|14|+0.60597|[0.45322, 0.78965]|+0.51413|14|
|harmonic-fista|weak_nmse_contrib|14|+3.3274e-05|[2.1268e-05, 4.5124e-05]|+3.9452e-05|2|
|harmonic-fista|other_nmse_contrib|14|-0.00013429|[-0.00017113, -0.00010175]|-0.00012536|14|
|harmonic-fista|myo_hfen|14|-0.015303|[-0.033719, -0.003407]|-0.010288|12|
|harmonic-fista|myo_nmse_contrib|14|-2.5218e-05|[-3.188e-05, -1.823e-05]|-2.68e-05|14|
|harmonic-fista|nonmyo_nmse_contrib|14|-7.5795e-05|[-0.0001096, -4.4648e-05]|-6.0878e-05|12|
|harmonic-fista|sense_psnr_roi|14|+0.837|[0.67112, 1.0347]|+0.81362|14|
|harmonic-fista|sense_hfen_roi|14|-0.0065319|[-0.011881, -0.0017125]|-0.0044332|12|
|harmonic-fista|sense_xt_ssim|14|+0.040397|[0.02951, 0.052521]|+0.037723|14|
|harmonic-fista|complex_psnr|14|+1.0595|[0.88878, 1.2659]|+1.0147|14|
|harmonic-fista|dynamic_complex_psnr|14|+0.62779|[0.47451, 0.80339]|+0.53374|14|
|harmonic-fista|val_k_res|14|-0.031687|[-0.046532, -0.018904]|-0.022954|14|
|harmonic-fista|train_residual|14|-0.00060149|[-0.00075076, -0.00044591]|-0.00057045|14|
|harmonic-fista|myo_sense_psnr|14|+1.0174|[0.74218, 1.4181]|+0.75862|14|
|harmonic-fista|myo_sense_hfen|14|-0.003773|[-0.021454, 0.0084867]|+0.0033951|5|
|harmonic-fista|mean_dice_edes|14|+0.0086205|[-0.0041172, 0.023058]|-0.00079564|7|
|harmonic-fista|lv_dice_edes|14|+0.008745|[-0.0052046, 0.028268]|-0.0028168|6|
|harmonic-fista|myo_dice_edes|14|+0.0076395|[-0.0099909, 0.028672]|-0.008018|6|
|harmonic-fista|rv_dice_edes|9|-0.0038626|[-0.01217, 0.0035054]|+0.002259|6|
|harmonic-fista|lv_myo_hd95_mm|14|-0.2217|[-0.67994, 0.1613]|+0|6|
|harmonic-fista|lv_hd95_mm|14|-0.015378|[-0.49386, 0.39692]|+0|5|
|harmonic-fista|myo_hd95_mm|14|-0.42802|[-0.96594, 0.011733]|-0.081329|8|
|harmonic-fista|rv_hd95_mm|9|+0.22333|[-0.25343, 0.89989]|+0|2|
|harmonic-fista|abs_lv_fac_err_auto_pp|14|-2.7163|[-8.547, 1.4588]|+1.3796|5|
|harmonic-fista|abs_lv_fac_err_oracle_pp|14|+5.4287|[-3.548, 17.803]|+3.0001|2|
|fista-prompt|psnr_roi|14|+0.37723|[-0.71745, 1.622]|-0.13604|7|
|fista-prompt|psnr_full|14|-2.6412|[-3.271, -1.9163]|-3.156|1|
|fista-prompt|ssim_roi|14|-0.02625|[-0.04729, -0.0056948]|-0.029589|5|
|fista-prompt|xt_ssim|14|-0.065993|[-0.089558, -0.042647]|-0.073309|1|
|fista-prompt|hfen_roi|14|-0.027601|[-0.052617, -0.00053381]|-0.033286|12|
|fista-prompt|anat_heart_psnr_db|14|+0.29587|[-0.55519, 1.2274]|-0.24501|6|
|fista-prompt|anat_myo_psnr_db|14|-1.7041|[-3.1541, -0.0047047]|-2.7244|3|
|fista-prompt|anat_lv_psnr_db|14|+0.33258|[-0.34502, 1.0595]|-0.32632|6|
|fista-prompt|mean_dice_edes|14|-0.0096423|[-0.028819, 0.013153]|-0.0098637|2|
|fista-prompt|lv_dice_edes|14|-0.021211|[-0.037165, -0.009184]|-0.013216|1|
|fista-prompt|myo_dice_edes|14|-0.021749|[-0.049239, 0.0016857]|-0.014846|4|
|fista-prompt|rv_dice_edes|9|+0.045037|[-0.0095605, 0.13198]|-0.0042402|4|
|fista-prompt|lv_myo_hd95_mm|14|+0.21106|[-0.47675, 1.0094]|+0.16312|4|
|fista-prompt|lv_hd95_mm|14|-0.49078|[-1.5404, 0.28271]|+0|4|
|fista-prompt|myo_hd95_mm|14|+0.91289|[0.19758, 2.0396]|+0.28843|1|
|fista-prompt|rv_hd95_mm|9|-2.6958|[-7.2823, 0.18104]|-0.3446|5|
|fista-prompt|abs_lv_fac_err_auto_pp|14|+4.1427|[-2.608, 11.347]|+2.6821|4|
|fista-prompt|abs_lv_fac_err_oracle_pp|14|+3.3534|[-10.464, 16.378]|+1.5047|6|
|fista_dc-fista|psnr_roi|14|+0.5508|[0.44845, 0.65318]|+0.56341|14|
|fista_dc-fista|psnr_full|14|+1.8132|[1.7259, 1.8939]|+1.8186|14|
|fista_dc-fista|ssim_roi|14|+0.015108|[0.011201, 0.018839]|+0.017074|14|
|fista_dc-fista|xt_ssim|14|+0.014396|[0.0097566, 0.018928]|+0.015591|14|
|fista_dc-fista|hfen_roi|14|-0.0081144|[-0.010177, -0.0059935]|-0.0085052|14|
|fista_dc-fista|anat_heart_psnr_db|14|+0.27205|[0.2206, 0.32286]|+0.27123|14|
|fista_dc-fista|anat_myo_psnr_db|14|+0.45311|[0.35671, 0.549]|+0.48087|14|
|fista_dc-fista|anat_lv_psnr_db|14|+0.17133|[0.13966, 0.20163]|+0.16977|14|
|fista_dc-fista|weak_nmse_contrib|14|-7.9748e-05|[-0.00011034, -4.964e-05]|-8.1473e-05|14|
|fista_dc-fista|other_nmse_contrib|14|-0.00012389|[-0.00015469, -9.1389e-05]|-0.00013359|14|
|fista_dc-fista|myo_hfen|14|-0.0090875|[-0.011753, -0.0065741]|-0.0079158|14|
|fista_dc-fista|myo_nmse_contrib|14|-1.2681e-05|[-1.6363e-05, -8.8321e-06]|-1.4263e-05|14|
|fista_dc-fista|nonmyo_nmse_contrib|14|-0.00019096|[-0.00024398, -0.00013438]|-0.00022258|14|
|fista_expected-fista_dc|psnr_roi|14|+2.1425|[1.6782, 2.6143]|+2.1741|14|
|fista_expected-fista_dc|psnr_full|14|+6.6064|[6.0205, 7.1532]|+6.9236|14|
|fista_expected-fista_dc|ssim_roi|14|+0.028859|[0.022766, 0.034774]|+0.030753|14|
|fista_expected-fista_dc|xt_ssim|14|+0.030915|[0.023248, 0.038544]|+0.030485|14|
|fista_expected-fista_dc|hfen_roi|14|-0.01133|[-0.013696, -0.0089446]|-0.012337|14|
|fista_expected-fista_dc|anat_heart_psnr_db|14|+1.1451|[0.90317, 1.3903]|+1.1158|14|
|fista_expected-fista_dc|anat_myo_psnr_db|14|+2.0501|[1.4022, 2.7293]|+1.9439|14|
|fista_expected-fista_dc|anat_lv_psnr_db|14|+0.88878|[0.74561, 1.0287]|+0.85073|14|
|fista_expected-fista_dc|weak_nmse_contrib|14|-0.00015214|[-0.00020963, -9.4953e-05]|-0.00015568|14|
|fista_expected-fista_dc|other_nmse_contrib|14|-0.00040182|[-0.00049332, -0.0002995]|-0.00046064|14|
|fista_expected-fista_dc|myo_hfen|14|-0.021215|[-0.031685, -0.01268]|-0.0151|14|
|fista_expected-fista_dc|myo_nmse_contrib|14|-3.9078e-05|[-5.2444e-05, -2.552e-05]|-4.0022e-05|14|
|fista_expected-fista_dc|nonmyo_nmse_contrib|14|-0.00051487|[-0.00064761, -0.00037037]|-0.00059063|14|
|harmonic_dc-prompt|psnr_roi|14|+1.3391|[0.20615, 2.6061]|+0.79078|10|
|harmonic_dc-prompt|psnr_full|14|-0.69931|[-1.3241, 0.035881]|-1.1686|3|
|harmonic_dc-prompt|ssim_roi|14|+0.0082108|[-0.011057, 0.026752]|+0.0073458|8|
|harmonic_dc-prompt|xt_ssim|14|-0.014714|[-0.033512, 0.0045174]|-0.016994|5|
|harmonic_dc-prompt|hfen_roi|14|-0.045358|[-0.071559, -0.018563]|-0.044319|12|
|harmonic_dc-prompt|anat_heart_psnr_db|14|+1.147|[0.29151, 2.0495]|+0.64887|12|
|harmonic_dc-prompt|anat_myo_psnr_db|14|-0.32385|[-1.7174, 1.2763]|-1.1592|3|
|harmonic_dc-prompt|anat_lv_psnr_db|14|+1.1107|[0.40585, 1.8252]|+1.1208|11|
|harmonic-prompt|psnr_roi|14|+0.73506|[-0.45405, 2.0849]|-0.080978|7|
|harmonic-prompt|psnr_full|14|-2.4275|[-3.0594, -1.6884]|-2.9689|1|
|harmonic-prompt|ssim_roi|14|-0.0071893|[-0.02905, 0.014198]|-0.017388|6|
|harmonic-prompt|xt_ssim|14|-0.028383|[-0.051271, -0.0048491]|-0.028544|4|
|harmonic-prompt|hfen_roi|14|-0.038923|[-0.064503, -0.012529]|-0.03915|12|
|harmonic-prompt|anat_heart_psnr_db|14|+0.88705|[0.031602, 1.8179]|+0.36553|9|
|harmonic-prompt|anat_myo_psnr_db|14|-0.70593|[-2.1384, 0.96152]|-1.5561|3|
|harmonic-prompt|anat_lv_psnr_db|14|+0.93855|[0.23409, 1.6594]|+0.89556|11|
|harmonic-prompt|mean_dice_edes|14|-0.0010218|[-0.017753, 0.020872]|-0.010444|4|
|harmonic-prompt|lv_dice_edes|14|-0.012466|[-0.019317, -0.0050306]|-0.015816|2|
|harmonic-prompt|myo_dice_edes|14|-0.014109|[-0.033641, 0.0072612]|-0.018936|4|
|harmonic-prompt|rv_dice_edes|9|+0.041174|[-0.0097817, 0.12378]|-0.0054611|4|
|harmonic-prompt|lv_myo_hd95_mm|14|-0.010642|[-0.88896, 0.7775]|+0.14476|3|
|harmonic-prompt|lv_hd95_mm|14|-0.50616|[-1.8491, 0.50638]|+0.16544|3|
|harmonic-prompt|myo_hd95_mm|14|+0.48488|[-0.072806, 1.3055]|+0.16544|3|
|harmonic-prompt|rv_hd95_mm|9|-2.4725|[-6.9571, 0.21282]|+0|4|
|harmonic-prompt|abs_lv_fac_err_auto_pp|14|+1.4264|[-3.396, 4.6693]|+1.7784|2|
|harmonic-prompt|abs_lv_fac_err_oracle_pp|14|+8.7821|[4.6769, 15.25]|+6.4168|1|

### 1.5T (n=11)

|Сравнение|Метрика|n|Δ|95% ДИ|Медиана Δ|Побед|
|---|---|---:|---:|---|---:|---:|
|harmonic_expected-prompt|psnr_roi|11|+3.22|[0.99639, 5.2625]|+4.1309|8|
|harmonic_expected-prompt|psnr_full|11|+8.3028|[6.0125, 10.411]|+9.1692|11|
|harmonic_expected-prompt|ssim_roi|11|+0.024244|[-0.0021318, 0.047526]|+0.040082|8|
|harmonic_expected-prompt|xt_ssim|11|+0.026686|[-0.0080101, 0.059514]|+0.044942|8|
|harmonic_expected-prompt|hfen_roi|11|-0.06201|[-0.11479, -0.0073956]|-0.075835|8|
|harmonic_expected-prompt|anat_heart_psnr_db|11|+1.6033|[0.11834, 2.927]|+2.4358|8|
|harmonic_expected-prompt|anat_myo_psnr_db|11|+1.5382|[-0.35098, 3.2292]|+3.1166|8|
|harmonic_expected-prompt|anat_lv_psnr_db|11|+2.0026|[0.055703, 3.7897]|+2.6198|9|
|fista_expected-prompt|psnr_roi|11|+2.3073|[0.14022, 4.2828]|+3.7076|8|
|fista_expected-prompt|psnr_full|11|+7.3293|[4.9903, 9.5002]|+8.7402|11|
|fista_expected-prompt|ssim_roi|11|+0.011091|[-0.018372, 0.036644]|+0.032952|8|
|fista_expected-prompt|xt_ssim|11|+0.013245|[-0.023403, 0.048262]|+0.039337|7|
|fista_expected-prompt|hfen_roi|11|-0.040408|[-0.09439, 0.017002]|-0.076288|7|
|fista_expected-prompt|anat_heart_psnr_db|11|+0.86414|[-0.5375, 2.1159]|+1.3836|8|
|fista_expected-prompt|anat_myo_psnr_db|11|+0.96933|[-0.84874, 2.556]|+2.6241|8|
|fista_expected-prompt|anat_lv_psnr_db|11|+1.4047|[-0.44062, 3.0586]|+2.391|8|
|harmonic_expected-fista_expected|psnr_roi|11|+0.91272|[0.55784, 1.3522]|+0.65681|11|
|harmonic_expected-fista_expected|psnr_full|11|+0.97342|[0.66216, 1.3374]|+0.78709|11|
|harmonic_expected-fista_expected|ssim_roi|11|+0.013153|[0.0087536, 0.018126]|+0.011473|11|
|harmonic_expected-fista_expected|xt_ssim|11|+0.01344|[0.0072219, 0.020121]|+0.013306|9|
|harmonic_expected-fista_expected|hfen_roi|11|-0.021602|[-0.034515, -0.0095202]|-0.023375|7|
|harmonic_expected-fista_expected|anat_heart_psnr_db|11|+0.73916|[0.43113, 1.1287]|+0.44205|11|
|harmonic_expected-fista_expected|anat_myo_psnr_db|11|+0.56883|[0.39534, 0.76004]|+0.48972|11|
|harmonic_expected-fista_expected|anat_lv_psnr_db|11|+0.59795|[0.41534, 0.82249]|+0.49455|11|
|harmonic_expected-fista_expected|weak_nmse_contrib|11|-1.1399e-05|[-2.3903e-05, -7.127e-07]|-4.5361e-07|11|
|harmonic_expected-fista_expected|other_nmse_contrib|11|-0.00014794|[-0.00024264, -7.3432e-05]|-0.0001293|11|
|harmonic_expected-fista_expected|myo_hfen|11|-0.00097446|[-0.0098501, 0.0063401]|-0.0021453|6|
|harmonic_expected-fista_expected|myo_nmse_contrib|11|-6.3518e-06|[-1.0294e-05, -3.1865e-06]|-3.0331e-06|11|
|harmonic_expected-fista_expected|nonmyo_nmse_contrib|11|-0.00015299|[-0.00024899, -7.32e-05]|-0.00010979|11|
|harmonic_dc-fista_dc|psnr_roi|11|+0.50807|[0.24446, 0.83708]|+0.42621|10|
|harmonic_dc-fista_dc|psnr_full|11|+0.21888|[0.10727, 0.33927]|+0.15972|10|
|harmonic_dc-fista_dc|ssim_roi|11|+0.01357|[0.0093888, 0.018445]|+0.014226|11|
|harmonic_dc-fista_dc|xt_ssim|11|+0.016059|[0.0090686, 0.023377]|+0.013417|9|
|harmonic_dc-fista_dc|hfen_roi|11|-0.022285|[-0.034353, -0.011014]|-0.02539|9|
|harmonic_dc-fista_dc|anat_heart_psnr_db|11|+0.60403|[0.33067, 0.9634]|+0.3196|11|
|harmonic_dc-fista_dc|anat_myo_psnr_db|11|+0.56772|[0.4233, 0.72015]|+0.50783|11|
|harmonic_dc-fista_dc|anat_lv_psnr_db|11|+0.50634|[0.34778, 0.69218]|+0.38931|11|
|harmonic_dc-fista_dc|weak_nmse_contrib|11|-2.6352e-06|[-1.4142e-05, 5.3604e-06]|+1.4717e-06|3|
|harmonic_dc-fista_dc|other_nmse_contrib|11|-0.00014399|[-0.00024518, -6.4097e-05]|-0.00010405|10|
|harmonic_dc-fista_dc|myo_hfen|11|-0.0065896|[-0.015447, 0.00048321]|-0.005209|8|
|harmonic_dc-fista_dc|myo_nmse_contrib|11|-8.513e-06|[-1.2542e-05, -5.1531e-06]|-7.3492e-06|11|
|harmonic_dc-fista_dc|nonmyo_nmse_contrib|11|-0.00013811|[-0.00024028, -5.2663e-05]|-6.6495e-05|10|
|harmonic-fista|psnr_roi|11|+0.44058|[0.19641, 0.73248]|+0.40613|10|
|harmonic-fista|psnr_full|11|+0.25544|[0.18644, 0.3283]|+0.20925|11|
|harmonic-fista|ssim_roi|11|+0.013323|[0.0089059, 0.018404]|+0.013224|11|
|harmonic-fista|xt_ssim|11|+0.016596|[0.0083349, 0.025]|+0.014846|9|
|harmonic-fista|hfen_roi|11|-0.022833|[-0.03483, -0.011555]|-0.027694|9|
|harmonic-fista|anat_heart_psnr_db|11|+0.5938|[0.33025, 0.9381]|+0.33196|11|
|harmonic-fista|anat_myo_psnr_db|11|+0.58009|[0.43857, 0.72763]|+0.52037|11|
|harmonic-fista|anat_lv_psnr_db|11|+0.52726|[0.36812, 0.70738]|+0.42851|11|
|harmonic-fista|weak_nmse_contrib|11|+1.7615e-06|[-1.0653e-05, 1.0957e-05]|+3.373e-06|2|
|harmonic-fista|other_nmse_contrib|11|-0.00014686|[-0.00024875, -6.3917e-05]|-9.9227e-05|10|
|harmonic-fista|myo_hfen|11|-0.0090386|[-0.017912, -0.0018803]|-0.0084513|8|
|harmonic-fista|myo_nmse_contrib|11|-9.4758e-06|[-1.3657e-05, -5.874e-06]|-8.4566e-06|11|
|harmonic-fista|nonmyo_nmse_contrib|11|-0.00013562|[-0.00023967, -4.7313e-05]|-5.3512e-05|9|
|harmonic-fista|sense_psnr_roi|11|+0.90146|[0.57152, 1.3134]|+0.6895|11|
|harmonic-fista|sense_hfen_roi|11|-0.022715|[-0.035314, -0.010914]|-0.027663|9|
|harmonic-fista|sense_xt_ssim|11|+0.01482|[0.0069997, 0.022825]|+0.017815|8|
|harmonic-fista|complex_psnr|11|+0.94122|[0.70167, 1.2348]|+0.73279|11|
|harmonic-fista|dynamic_complex_psnr|11|+0.83297|[0.55832, 1.1968]|+0.55343|11|
|harmonic-fista|val_k_res|11|-0.048769|[-0.063933, -0.033384]|-0.05307|11|
|harmonic-fista|train_residual|11|-0.00058222|[-0.00080215, -0.00040079]|-0.00049277|11|
|harmonic-fista|myo_sense_psnr|11|+0.68743|[0.5117, 0.87629]|+0.65358|11|
|harmonic-fista|myo_sense_hfen|11|-0.0051311|[-0.014933, 0.002749]|-0.0062847|6|
|harmonic-fista|mean_dice_edes|11|-0.0027152|[-0.007779, 0.0032885]|-0.0049007|2|
|harmonic-fista|lv_dice_edes|11|-0.0009845|[-0.0055071, 0.0036858]|-0.0024997|4|
|harmonic-fista|myo_dice_edes|11|-0.0047746|[-0.012272, 0.0047842]|-0.0094024|2|
|harmonic-fista|rv_dice_edes|11|-0.0023865|[-0.0074586, 0.0031998]|-0.0051229|3|
|harmonic-fista|lv_myo_hd95_mm|11|+0.0073237|[-0.054781, 0.086251]|+0|2|
|harmonic-fista|lv_hd95_mm|11|+0.027088|[-0.10074, 0.182]|+0|1|
|harmonic-fista|myo_hd95_mm|11|-0.012441|[-0.031439, 0]|+0|2|
|harmonic-fista|rv_hd95_mm|11|-0.036409|[-0.32815, 0.24171]|+0|3|
|harmonic-fista|abs_lv_fac_err_auto_pp|11|+0.32399|[-0.59889, 1.1636]|+0.92734|4|
|harmonic-fista|abs_lv_fac_err_oracle_pp|11|+0.27088|[-0.70705, 1.1941]|+0.51855|3|
|fista-prompt|psnr_roi|11|-0.5553|[-2.0117, 0.89627]|-0.49426|4|
|fista-prompt|psnr_full|11|-0.027782|[-0.95486, 0.98914]|-0.64913|5|
|fista-prompt|ssim_roi|11|-0.04296|[-0.068628, -0.018693]|-0.032133|2|
|fista-prompt|xt_ssim|11|-0.036251|[-0.067345, -0.0038659]|-0.059243|4|
|fista-prompt|hfen_roi|11|-0.016393|[-0.068665, 0.038179]|-0.042894|7|
|fista-prompt|anat_heart_psnr_db|11|-0.49913|[-1.6013, 0.55599]|-0.070749|3|
|fista-prompt|anat_myo_psnr_db|11|-1.0116|[-2.1545, 0.075297]|-0.46862|4|
|fista-prompt|anat_lv_psnr_db|11|+0.59529|[-1.1839, 2.2008]|+1.389|8|
|fista-prompt|mean_dice_edes|11|-0.023083|[-0.089364, 0.024523]|-5.292e-05|5|
|fista-prompt|lv_dice_edes|11|-0.0037271|[-0.014531, 0.0076832]|-0.0068011|4|
|fista-prompt|myo_dice_edes|11|+0.0053759|[-0.028559, 0.044704]|-0.002532|4|
|fista-prompt|rv_dice_edes|11|-0.070898|[-0.2509, 0.040124]|+0.01101|7|
|fista-prompt|lv_myo_hd95_mm|11|-0.98636|[-2.6929, 0.066568]|+0|3|
|fista-prompt|lv_hd95_mm|11|-0.13257|[-0.50469, 0.14058]|+0|3|
|fista-prompt|myo_hd95_mm|11|-1.8401|[-5.1626, 0.029419]|+0|3|
|fista-prompt|rv_hd95_mm|11|+4.2126|[-0.75135, 13.289]|+0|5|
|fista-prompt|abs_lv_fac_err_auto_pp|11|-0.82589|[-7.3724, 3.6371]|+2.5893|3|
|fista-prompt|abs_lv_fac_err_oracle_pp|11|+2.5104|[0.26628, 4.5422]|+3.267|2|
|fista_dc-fista|psnr_roi|11|+0.62159|[0.46263, 0.78019]|+0.71157|11|
|fista_dc-fista|psnr_full|11|+1.5804|[1.3226, 1.8084]|+1.7889|11|
|fista_dc-fista|ssim_roi|11|+0.018928|[0.014359, 0.023812]|+0.017318|11|
|fista_dc-fista|xt_ssim|11|+0.017141|[0.012224, 0.02293]|+0.013387|11|
|fista_dc-fista|hfen_roi|11|-0.0086284|[-0.010477, -0.0067466]|-0.0087742|11|
|fista_dc-fista|anat_heart_psnr_db|11|+0.29811|[0.22206, 0.37707]|+0.28843|11|
|fista_dc-fista|anat_myo_psnr_db|11|+0.40598|[0.28314, 0.52731]|+0.37047|11|
|fista_dc-fista|anat_lv_psnr_db|11|+0.17239|[0.15012, 0.19602]|+0.16642|11|
|fista_dc-fista|weak_nmse_contrib|11|-5.1853e-05|[-7.3252e-05, -3.0403e-05]|-4.529e-05|11|
|fista_dc-fista|other_nmse_contrib|11|-0.00010513|[-0.00013036, -8.1509e-05]|-9.9332e-05|11|
|fista_dc-fista|myo_hfen|11|-0.0075423|[-0.0087619, -0.0063386]|-0.0073524|11|
|fista_dc-fista|myo_nmse_contrib|11|-5.964e-06|[-9.6549e-06, -3.2356e-06]|-3.3359e-06|11|
|fista_dc-fista|nonmyo_nmse_contrib|11|-0.00015102|[-0.00019077, -0.00011134]|-0.00014484|11|
|fista_expected-fista_dc|psnr_roi|11|+2.241|[1.4435, 3.0584]|+2.6025|11|
|fista_expected-fista_dc|psnr_full|11|+5.7767|[4.1311, 7.3307]|+6.1835|11|
|fista_expected-fista_dc|ssim_roi|11|+0.035123|[0.027257, 0.043482]|+0.030958|11|
|fista_expected-fista_dc|xt_ssim|11|+0.032355|[0.023894, 0.041808]|+0.028049|11|
|fista_expected-fista_dc|hfen_roi|11|-0.015387|[-0.018969, -0.011977]|-0.014372|11|
|fista_expected-fista_dc|anat_heart_psnr_db|11|+1.0652|[0.75103, 1.3789]|+1.215|11|
|fista_expected-fista_dc|anat_myo_psnr_db|11|+1.575|[0.77168, 2.4062]|+1.2498|8|
|fista_expected-fista_dc|anat_lv_psnr_db|11|+0.63698|[0.52986, 0.75741]|+0.64609|11|
|fista_expected-fista_dc|weak_nmse_contrib|11|-6.8201e-05|[-0.00011198, -2.4582e-05]|-5.9633e-05|10|
|fista_expected-fista_dc|other_nmse_contrib|11|-0.00028715|[-0.00036879, -0.00021434]|-0.00027956|11|
|fista_expected-fista_dc|myo_hfen|11|-0.019804|[-0.025778, -0.014248]|-0.017089|11|
|fista_expected-fista_dc|myo_nmse_contrib|11|-1.5151e-05|[-2.9343e-05, -3.712e-06]|-1.0477e-05|8|
|fista_expected-fista_dc|nonmyo_nmse_contrib|11|-0.0003402|[-0.00044585, -0.00023911]|-0.00031781|11|
|harmonic_dc-prompt|psnr_roi|11|+0.57436|[-0.98425, 2.1151]|+0.47751|7|
|harmonic_dc-prompt|psnr_full|11|+1.7715|[0.79771, 2.8354]|+0.77071|10|
|harmonic_dc-prompt|ssim_roi|11|-0.010461|[-0.033025, 0.010604]|+0.00036415|6|
|harmonic_dc-prompt|xt_ssim|11|-0.0030507|[-0.032617, 0.02621]|+0.0013326|6|
|harmonic_dc-prompt|hfen_roi|11|-0.047306|[-0.098522, 0.0056197]|-0.055987|8|
|harmonic_dc-prompt|anat_heart_psnr_db|11|+0.403|[-0.82257, 1.5745]|+0.71471|7|
|harmonic_dc-prompt|anat_myo_psnr_db|11|-0.037918|[-1.3283, 1.1827]|+0.39987|6|
|harmonic_dc-prompt|anat_lv_psnr_db|11|+1.274|[-0.58914, 2.9712]|+1.8415|8|
|harmonic-prompt|psnr_roi|11|-0.11472|[-1.5562, 1.3558]|-0.43089|5|
|harmonic-prompt|psnr_full|11|+0.22766|[-0.67925, 1.225]|-0.2425|5|
|harmonic-prompt|ssim_roi|11|-0.029636|[-0.051243, -0.0075849]|-0.026353|2|
|harmonic-prompt|xt_ssim|11|-0.019654|[-0.048034, 0.0099033]|-0.028424|4|
|harmonic-prompt|hfen_roi|11|-0.039226|[-0.08999, 0.012403]|-0.04281|8|
|harmonic-prompt|anat_heart_psnr_db|11|+0.09467|[-1.0787, 1.2465]|+0.23538|7|
|harmonic-prompt|anat_myo_psnr_db|11|-0.43152|[-1.6395, 0.73791]|-0.15027|5|
|harmonic-prompt|anat_lv_psnr_db|11|+1.1225|[-0.7244, 2.8168]|+1.6704|8|
|harmonic-prompt|mean_dice_edes|11|-0.025798|[-0.091509, 0.019533]|-0.012283|4|
|harmonic-prompt|lv_dice_edes|11|-0.0047116|[-0.013946, 0.0055828]|-0.013395|4|
|harmonic-prompt|myo_dice_edes|11|+0.00060125|[-0.028517, 0.036835]|-0.021342|4|
|harmonic-prompt|rv_dice_edes|11|-0.073284|[-0.25304, 0.037574]|+4.3476e-05|6|
|harmonic-prompt|lv_myo_hd95_mm|11|-0.97903|[-2.6924, 0.027948]|+0|3|
|harmonic-prompt|lv_hd95_mm|11|-0.10548|[-0.32685, 0.058837]|+0|3|
|harmonic-prompt|myo_hd95_mm|11|-1.8526|[-5.1816, 0.026477]|+0|3|
|harmonic-prompt|rv_hd95_mm|11|+4.1762|[-0.72488, 13.243]|+0|4|
|harmonic-prompt|abs_lv_fac_err_auto_pp|11|-0.5019|[-7.3154, 3.9778]|+2.6285|4|
|harmonic-prompt|abs_lv_fac_err_oracle_pp|11|+2.7813|[0.3904, 4.888]|+3.8044|2|

### 3.0T (n=9)

|Сравнение|Метрика|n|Δ|95% ДИ|Медиана Δ|Побед|
|---|---|---:|---:|---|---:|---:|
|harmonic_expected-prompt|psnr_roi|9|+4.711|[3.5991, 5.7836]|+4.8515|9|
|harmonic_expected-prompt|psnr_full|9|+9.009|[7.5904, 10.162]|+9.4927|9|
|harmonic_expected-prompt|ssim_roi|9|+0.078904|[0.046871, 0.11255]|+0.093597|8|
|harmonic_expected-prompt|xt_ssim|9|+0.074635|[0.010542, 0.14859]|+0.055254|8|
|harmonic_expected-prompt|hfen_roi|9|-0.14557|[-0.22003, -0.07483]|-0.14995|8|
|harmonic_expected-prompt|anat_heart_psnr_db|9|+4.5607|[3.1809, 5.7938]|+5.1584|9|
|harmonic_expected-prompt|anat_myo_psnr_db|9|+2.3231|[1.1308, 3.9343]|+2.0542|9|
|harmonic_expected-prompt|anat_lv_psnr_db|9|+4.4412|[3.0299, 5.9208]|+4.5274|9|
|fista_expected-prompt|psnr_roi|9|+3.7962|[2.6574, 4.8623]|+4.0555|9|
|fista_expected-prompt|psnr_full|9|+7.9878|[6.5177, 9.2354]|+8.5292|9|
|fista_expected-prompt|ssim_roi|9|+0.060334|[0.027087, 0.093474]|+0.074454|8|
|fista_expected-prompt|xt_ssim|9|+0.063011|[0.0090581, 0.12866]|+0.043413|8|
|fista_expected-prompt|hfen_roi|9|-0.11828|[-0.19094, -0.046891]|-0.12724|8|
|fista_expected-prompt|anat_heart_psnr_db|9|+3.8262|[2.3645, 5.1593]|+4.249|8|
|fista_expected-prompt|anat_myo_psnr_db|9|+1.7451|[0.45565, 3.4126]|+1.5734|7|
|fista_expected-prompt|anat_lv_psnr_db|9|+3.7443|[2.1864, 5.2751]|+4.0251|8|
|harmonic_expected-fista_expected|psnr_roi|9|+0.91474|[0.7222, 1.116]|+0.85166|9|
|harmonic_expected-fista_expected|psnr_full|9|+1.0212|[0.84168, 1.2073]|+0.97552|9|
|harmonic_expected-fista_expected|ssim_roi|9|+0.01857|[0.014463, 0.022819]|+0.016198|9|
|harmonic_expected-fista_expected|xt_ssim|9|+0.011624|[-0.0006058, 0.021683]|+0.011841|8|
|harmonic_expected-fista_expected|hfen_roi|9|-0.027288|[-0.036856, -0.017855]|-0.026753|9|
|harmonic_expected-fista_expected|anat_heart_psnr_db|9|+0.73447|[0.55569, 0.90568]|+0.72116|9|
|harmonic_expected-fista_expected|anat_myo_psnr_db|9|+0.57801|[0.30232, 0.848]|+0.67958|8|
|harmonic_expected-fista_expected|anat_lv_psnr_db|9|+0.69682|[0.40251, 0.92286]|+0.81508|8|
|harmonic_expected-fista_expected|weak_nmse_contrib|9|-6.3665e-06|[-1.4143e-05, -1.8489e-06]|-1.8801e-06|9|
|harmonic_expected-fista_expected|other_nmse_contrib|9|-0.00021601|[-0.00045484, -7.5596e-05]|-8.2995e-05|9|
|harmonic_expected-fista_expected|myo_hfen|9|-0.015423|[-0.029418, -0.0031746]|-0.013387|7|
|harmonic_expected-fista_expected|myo_nmse_contrib|9|-1.3017e-05|[-2.2118e-05, -5.203e-06]|-5.8843e-06|8|
|harmonic_expected-fista_expected|nonmyo_nmse_contrib|9|-0.00020936|[-0.00044216, -7.6917e-05]|-8.8434e-05|9|
|harmonic_dc-fista_dc|psnr_roi|9|+0.79379|[0.5704, 1.0194]|+0.72916|9|
|harmonic_dc-fista_dc|psnr_full|9|+0.63879|[0.42629, 0.84565]|+0.69693|9|
|harmonic_dc-fista_dc|ssim_roi|9|+0.01606|[0.010763, 0.021768]|+0.014402|9|
|harmonic_dc-fista_dc|xt_ssim|9|+0.0086126|[-0.0035873, 0.019621]|+0.01161|7|
|harmonic_dc-fista_dc|hfen_roi|9|-0.027562|[-0.037293, -0.017934]|-0.027999|9|
|harmonic_dc-fista_dc|anat_heart_psnr_db|9|+0.74272|[0.56428, 0.91314]|+0.71131|9|
|harmonic_dc-fista_dc|anat_myo_psnr_db|9|+0.58964|[0.29807, 0.86063]|+0.69881|8|
|harmonic_dc-fista_dc|anat_lv_psnr_db|9|+0.70816|[0.42893, 0.92077]|+0.80385|8|
|harmonic_dc-fista_dc|weak_nmse_contrib|9|-1.4235e-07|[-8.6874e-06, 5.8653e-06]|+5.998e-07|4|
|harmonic_dc-fista_dc|other_nmse_contrib|9|-0.00021943|[-0.00046974, -7.2649e-05]|-7.8675e-05|9|
|harmonic_dc-fista_dc|myo_hfen|9|-0.015207|[-0.029579, -0.0021298]|-0.012477|7|
|harmonic_dc-fista_dc|myo_nmse_contrib|9|-1.2564e-05|[-2.0887e-05, -5.2878e-06]|-7.0053e-06|8|
|harmonic_dc-fista_dc|nonmyo_nmse_contrib|9|-0.00020701|[-0.00045341, -6.6652e-05]|-8.3055e-05|9|
|harmonic-fista|psnr_roi|9|+0.74539|[0.50711, 0.98682]|+0.73223|9|
|harmonic-fista|psnr_full|9|+0.55247|[0.35002, 0.76168]|+0.60148|9|
|harmonic-fista|ssim_roi|9|+0.013393|[0.0067618, 0.020406]|+0.0082613|9|
|harmonic-fista|xt_ssim|9|+0.0053803|[-0.0067631, 0.017383]|+0.0038982|6|
|harmonic-fista|hfen_roi|9|-0.028289|[-0.038199, -0.01855]|-0.028773|9|
|harmonic-fista|anat_heart_psnr_db|9|+0.75933|[0.58362, 0.9274]|+0.71588|9|
|harmonic-fista|anat_myo_psnr_db|9|+0.61392|[0.32401, 0.88296]|+0.73516|8|
|harmonic-fista|anat_lv_psnr_db|9|+0.73028|[0.45603, 0.93991]|+0.81131|8|
|harmonic-fista|weak_nmse_contrib|9|+4.325e-06|[-5.8339e-06, 1.2916e-05]|+2.4163e-06|1|
|harmonic-fista|other_nmse_contrib|9|-0.00022261|[-0.00047666, -7.3451e-05]|-7.8973e-05|9|
|harmonic-fista|myo_hfen|9|-0.016563|[-0.031159, -0.0032552]|-0.01306|7|
|harmonic-fista|myo_nmse_contrib|9|-1.2926e-05|[-2.1308e-05, -5.6227e-06]|-7.713e-06|8|
|harmonic-fista|nonmyo_nmse_contrib|9|-0.00020536|[-0.0004565, -6.1919e-05]|-8.4002e-05|9|
|harmonic-fista|sense_psnr_roi|9|+1.0081|[0.80247, 1.2233]|+0.95781|9|
|harmonic-fista|sense_hfen_roi|9|-0.029075|[-0.038833, -0.019456]|-0.029101|9|
|harmonic-fista|sense_xt_ssim|9|+0.01417|[0.0010419, 0.025889]|+0.012332|8|
|harmonic-fista|complex_psnr|9|+0.93676|[0.74468, 1.1362]|+0.9036|9|
|harmonic-fista|dynamic_complex_psnr|9|+0.98775|[0.77231, 1.2179]|+0.99723|9|
|harmonic-fista|val_k_res|9|-0.075619|[-0.097959, -0.052266]|-0.086645|9|
|harmonic-fista|train_residual|9|-0.00038103|[-0.00069225, -9.1542e-05]|-0.00044647|6|
|harmonic-fista|myo_sense_psnr|9|+0.61101|[0.33183, 0.87957]|+0.7097|8|
|harmonic-fista|myo_sense_hfen|9|-0.017021|[-0.03157, -0.0037509]|-0.013166|8|
|harmonic-fista|mean_dice_edes|9|+0.0074606|[0.0040044, 0.010319]|+0.0093887|8|
|harmonic-fista|lv_dice_edes|9|+0.0036001|[-0.0025862, 0.0082189]|+0.0069758|7|
|harmonic-fista|myo_dice_edes|9|+0.0037561|[-0.0042031, 0.010485]|+0.0079667|7|
|harmonic-fista|rv_dice_edes|9|+0.015025|[0.0054911, 0.026033]|+0.013223|8|
|harmonic-fista|lv_myo_hd95_mm|9|-0.015945|[-0.15509, 0.090473]|+0|1|
|harmonic-fista|lv_hd95_mm|9|-0.031889|[-0.24305, 0.14739]|+0|1|
|harmonic-fista|myo_hd95_mm|9|+0|[-0.10068, 0.10068]|+0|1|
|harmonic-fista|rv_hd95_mm|9|-0.38524|[-0.76837, -0.045234]|+0|4|
|harmonic-fista|abs_lv_fac_err_auto_pp|9|-0.58709|[-1.0348, -0.11049]|-0.66534|7|
|harmonic-fista|abs_lv_fac_err_oracle_pp|9|-0.27886|[-1.0984, 0.86246]|-0.65789|7|
|fista-prompt|psnr_roi|9|+3.2709|[2.1854, 4.4115]|+2.6041|9|
|fista-prompt|psnr_full|9|+5.6878|[4.4846, 7.0183]|+5.0454|9|
|fista-prompt|ssim_roi|9|+0.033253|[0.0019767, 0.071231]|+0.022792|7|
|fista-prompt|xt_ssim|9|+0.03195|[-0.017521, 0.10058]|+0.022911|6|
|fista-prompt|hfen_roi|9|-0.10914|[-0.17871, -0.041236]|-0.12108|8|
|fista-prompt|anat_heart_psnr_db|9|+3.673|[2.2165, 5.0218]|+4.0164|8|
|fista-prompt|anat_myo_psnr_db|9|+1.9517|[0.71983, 3.5642]|+1.7507|8|
|fista-prompt|anat_lv_psnr_db|9|+3.6458|[2.0529, 5.2206]|+3.9866|8|
|fista-prompt|mean_dice_edes|9|+0.1105|[-0.011491, 0.31123]|+0.026345|7|
|fista-prompt|lv_dice_edes|9|+0.10018|[-0.003564, 0.29528]|+0.00049256|5|
|fista-prompt|myo_dice_edes|9|+0.11258|[0.011064, 0.29529]|+0.032867|6|
|fista-prompt|rv_dice_edes|9|+0.11873|[-0.061009, 0.35142]|+0.021399|6|
|fista-prompt|lv_myo_hd95_mm|9|-5.1732|[-14.488, -0.19029]|-0.21574|6|
|fista-prompt|lv_hd95_mm|9|-4.6989|[-13.031, -0.067118]|+0|4|
|fista-prompt|myo_hd95_mm|9|-5.6475|[-16.038, -0.21381]|-0.43147|6|
|fista-prompt|rv_hd95_mm|9|-5.2875|[-16.99, 3.1807]|-0.43794|7|
|fista-prompt|abs_lv_fac_err_auto_pp|9|-2.3125|[-11.408, 2.5364]|+1.7419|1|
|fista-prompt|abs_lv_fac_err_oracle_pp|9|-3.4938|[-13.016, 2.1348]|+1.6359|3|
|fista_dc-fista|psnr_roi|9|+0.21222|[0.10573, 0.33274]|+0.15109|9|
|fista_dc-fista|psnr_full|9|+0.83659|[0.5705, 1.089]|+0.87954|9|
|fista_dc-fista|ssim_roi|9|+0.01218|[0.0050453, 0.020295]|+0.0056664|9|
|fista_dc-fista|xt_ssim|9|+0.013948|[0.0041448, 0.025582]|+0.0058279|8|
|fista_dc-fista|hfen_roi|9|-0.0025213|[-0.0036352, -0.0015299]|-0.0024035|9|
|fista_dc-fista|anat_heart_psnr_db|9|+0.058281|[0.044321, 0.071784]|+0.062626|9|
|fista_dc-fista|anat_myo_psnr_db|9|+0.021771|[0.0058218, 0.039003]|+0.015905|8|
|fista_dc-fista|anat_lv_psnr_db|9|+0.030963|[0.022636, 0.039403]|+0.031733|9|
|fista_dc-fista|weak_nmse_contrib|9|-1.7786e-05|[-3.279e-05, -5.2706e-06]|-3.7652e-06|8|
|fista_dc-fista|other_nmse_contrib|9|-2.5458e-05|[-3.7103e-05, -1.416e-05]|-2.1845e-05|9|
|fista_dc-fista|myo_hfen|9|-0.0021154|[-0.0024807, -0.0017648]|-0.0021337|9|
|fista_dc-fista|myo_nmse_contrib|9|-1.9385e-07|[-4.8971e-07, 9.6584e-08]|-1.207e-07|8|
|fista_dc-fista|nonmyo_nmse_contrib|9|-4.305e-05|[-6.7705e-05, -2.0788e-05]|-3.4654e-05|9|
|fista_expected-fista_dc|psnr_roi|9|+0.31316|[0.095834, 0.54585]|+0.19631|8|
|fista_expected-fista_dc|psnr_full|9|+1.4634|[0.78422, 2.1961]|+1.1869|8|
|fista_expected-fista_dc|ssim_roi|9|+0.014901|[0.0044617, 0.026641]|+0.0037293|8|
|fista_expected-fista_dc|xt_ssim|9|+0.017113|[0.0043207, 0.032226]|+0.0031001|8|
|fista_expected-fista_dc|hfen_roi|9|-0.0066169|[-0.010153, -0.0034818]|-0.0056929|9|
|fista_expected-fista_dc|anat_heart_psnr_db|9|+0.094952|[0.050074, 0.14091]|+0.078074|8|
|fista_expected-fista_dc|anat_myo_psnr_db|9|-0.22843|[-0.31824, -0.13575]|-0.22453|0|
|fista_expected-fista_dc|anat_lv_psnr_db|9|+0.067585|[0.0037191, 0.13527]|+0.076516|6|
|fista_expected-fista_dc|weak_nmse_contrib|9|-1.9289e-05|[-4.3005e-05, 1.1601e-06]|-4.6305e-07|6|
|fista_expected-fista_dc|other_nmse_contrib|9|-5.1919e-05|[-8.7432e-05, -2.4566e-05]|-3.2217e-05|9|
|fista_expected-fista_dc|myo_hfen|9|-0.010766|[-0.01427, -0.0081372]|-0.010394|9|
|fista_expected-fista_dc|myo_nmse_contrib|9|+6.4422e-06|[2.5415e-06, 1.1319e-05]|+5.4037e-06|0|
|fista_expected-fista_dc|nonmyo_nmse_contrib|9|-7.765e-05|[-0.00012612, -3.1594e-05]|-4.6923e-05|8|
|harmonic_dc-prompt|psnr_roi|9|+4.2769|[3.2037, 5.4448]|+3.9624|9|
|harmonic_dc-prompt|psnr_full|9|+7.1631|[6.0054, 8.407]|+6.7064|9|
|harmonic_dc-prompt|ssim_roi|9|+0.061493|[0.032337, 0.098648]|+0.0428|8|
|harmonic_dc-prompt|xt_ssim|9|+0.054511|[-0.0048926, 0.13075]|+0.044709|7|
|harmonic_dc-prompt|hfen_roi|9|-0.13923|[-0.21101, -0.071176]|-0.14621|8|
|harmonic_dc-prompt|anat_heart_psnr_db|9|+4.474|[3.0934, 5.7233]|+5.0842|9|
|harmonic_dc-prompt|anat_myo_psnr_db|9|+2.5631|[1.4138, 4.1708]|+2.1028|9|
|harmonic_dc-prompt|anat_lv_psnr_db|9|+4.3849|[2.9233, 5.9076]|+4.3991|9|
|harmonic-prompt|psnr_roi|9|+4.0163|[2.968, 5.2152]|+3.7102|9|
|harmonic-prompt|psnr_full|9|+6.2402|[5.0473, 7.6554]|+5.3934|9|
|harmonic-prompt|ssim_roi|9|+0.046646|[0.016352, 0.086703]|+0.029858|8|
|harmonic-prompt|xt_ssim|9|+0.037331|[-0.020977, 0.11554]|+0.023133|6|
|harmonic-prompt|hfen_roi|9|-0.13743|[-0.20898, -0.070154]|-0.14273|8|
|harmonic-prompt|anat_heart_psnr_db|9|+4.4323|[3.0566, 5.6935]|+5.0204|9|
|harmonic-prompt|anat_myo_psnr_db|9|+2.5656|[1.4193, 4.1824]|+2.0479|9|
|harmonic-prompt|anat_lv_psnr_db|9|+4.3761|[2.9049, 5.907]|+4.3832|9|
|harmonic-prompt|mean_dice_edes|9|+0.11796|[-0.0043935, 0.31956]|+0.03717|7|
|harmonic-prompt|lv_dice_edes|9|+0.10378|[-0.0012908, 0.2988]|+0.0036216|5|
|harmonic-prompt|myo_dice_edes|9|+0.11634|[0.01553, 0.29833]|+0.040191|7|
|harmonic-prompt|rv_dice_edes|9|+0.13375|[-0.053014, 0.37327]|+0.019647|8|
|harmonic-prompt|lv_myo_hd95_mm|9|-5.1891|[-14.48, -0.16871]|-0.21574|6|
|harmonic-prompt|lv_hd95_mm|9|-4.7308|[-12.966, -0.067118]|+0|4|
|harmonic-prompt|myo_hd95_mm|9|-5.6475|[-16.063, -0.17569]|-0.43147|5|
|harmonic-prompt|rv_hd95_mm|9|-5.6728|[-17.57, 2.9605]|-0.43147|7|
|harmonic-prompt|abs_lv_fac_err_auto_pp|9|-2.8996|[-11.914, 1.9117]|+0.9706|1|
|harmonic-prompt|abs_lv_fac_err_oracle_pp|9|-3.7726|[-13.282, 2.1077]|+1.1278|3|

## R8x_vista

### all (n=36)

|Сравнение|Метрика|n|Δ|95% ДИ|Медиана Δ|Побед|
|---|---|---:|---:|---|---:|---:|
|harmonic_expected-prompt|psnr_roi|36|+2.2686|[1.6714, 2.9141]|+2.1211|34|
|harmonic_expected-prompt|psnr_full|36|+6.9935|[6.391, 7.6111]|+6.6428|36|
|harmonic_expected-prompt|ssim_roi|36|+0.013203|[0.0082466, 0.017982]|+0.010695|27|
|harmonic_expected-prompt|xt_ssim|36|+0.0063216|[-0.0037473, 0.016124]|+0.0071025|20|
|harmonic_expected-prompt|hfen_roi|36|-0.03917|[-0.057129, -0.022857]|-0.016713|28|
|harmonic_expected-prompt|anat_heart_psnr_db|36|+1.1717|[0.66837, 1.669]|+1.0942|26|
|harmonic_expected-prompt|anat_myo_psnr_db|36|+0.78986|[0.15839, 1.4262]|+0.45969|22|
|harmonic_expected-prompt|anat_lv_psnr_db|36|+1.3921|[0.80452, 1.9953]|+0.75787|27|
|fista_expected-prompt|psnr_roi|36|+1.2654|[0.63595, 1.9436]|+1.0657|23|
|fista_expected-prompt|psnr_full|36|+6.0174|[5.3943, 6.6668]|+5.8312|36|
|fista_expected-prompt|ssim_roi|36|+0.00089598|[-0.0050052, 0.0066341]|-0.00069265|18|
|fista_expected-prompt|xt_ssim|36|-0.011001|[-0.02257, 0.00040585]|-0.0066832|17|
|fista_expected-prompt|hfen_roi|36|-0.024731|[-0.043994, -0.0071953]|-0.0012354|18|
|fista_expected-prompt|anat_heart_psnr_db|36|+0.32578|[-0.23912, 0.90522]|+0.039999|18|
|fista_expected-prompt|anat_myo_psnr_db|36|-0.024037|[-0.74, 0.66961]|-0.14284|17|
|fista_expected-prompt|anat_lv_psnr_db|36|+0.53787|[-0.1061, 1.1792]|+0.019555|19|
|harmonic_expected-fista_expected|psnr_roi|36|+1.0032|[0.80446, 1.223]|+0.78992|36|
|harmonic_expected-fista_expected|psnr_full|36|+0.97616|[0.80371, 1.164]|+0.77568|36|
|harmonic_expected-fista_expected|ssim_roi|36|+0.012307|[0.010277, 0.014425]|+0.013069|36|
|harmonic_expected-fista_expected|xt_ssim|36|+0.017323|[0.012232, 0.022615]|+0.013846|34|
|harmonic_expected-fista_expected|hfen_roi|36|-0.014439|[-0.019779, -0.0093872]|-0.0093724|29|
|harmonic_expected-fista_expected|anat_heart_psnr_db|36|+0.84587|[0.67564, 1.0266]|+0.77888|35|
|harmonic_expected-fista_expected|anat_myo_psnr_db|36|+0.8139|[0.6711, 0.98065]|+0.71159|36|
|harmonic_expected-fista_expected|anat_lv_psnr_db|36|+0.85427|[0.70729, 1.0163]|+0.8827|35|
|harmonic_expected-fista_expected|weak_nmse_contrib|36|-1.5092e-06|[-2.4382e-06, -7.8287e-07]|-6.2396e-07|35|
|harmonic_expected-fista_expected|other_nmse_contrib|36|-0.00010191|[-0.00014282, -7.122e-05]|-7.2972e-05|35|
|harmonic_expected-fista_expected|myo_hfen|36|-0.0046475|[-0.010532, 0.00041117]|-0.0018021|21|
|harmonic_expected-fista_expected|myo_nmse_contrib|36|-6.8425e-06|[-8.919e-06, -4.9548e-06]|-4.341e-06|36|
|harmonic_expected-fista_expected|nonmyo_nmse_contrib|36|-9.6578e-05|[-0.000136, -6.7138e-05]|-6.7716e-05|36|
|harmonic_dc-fista_dc|psnr_roi|36|+0.55838|[0.39908, 0.73539]|+0.35921|34|
|harmonic_dc-fista_dc|psnr_full|36|+0.28606|[0.18754, 0.39612]|+0.13411|36|
|harmonic_dc-fista_dc|ssim_roi|36|+0.01253|[0.010257, 0.014971]|+0.011165|36|
|harmonic_dc-fista_dc|xt_ssim|36|+0.0175|[0.011628, 0.023742]|+0.014347|31|
|harmonic_dc-fista_dc|hfen_roi|36|-0.016199|[-0.021621, -0.01105]|-0.011519|31|
|harmonic_dc-fista_dc|anat_heart_psnr_db|36|+0.66368|[0.53154, 0.79923]|+0.65972|35|
|harmonic_dc-fista_dc|anat_myo_psnr_db|36|+0.7224|[0.62518, 0.82016]|+0.73723|36|
|harmonic_dc-fista_dc|anat_lv_psnr_db|36|+0.70659|[0.59335, 0.82983]|+0.68601|35|
|harmonic_dc-fista_dc|weak_nmse_contrib|36|+5.9222e-06|[3.6514e-06, 8.2692e-06]|+4.1726e-06|4|
|harmonic_dc-fista_dc|other_nmse_contrib|36|-9.8416e-05|[-0.0001412, -6.6589e-05]|-6.9885e-05|35|
|harmonic_dc-fista_dc|myo_hfen|36|-0.0099366|[-0.016604, -0.0043859]|-0.004754|26|
|harmonic_dc-fista_dc|myo_nmse_contrib|36|-9.9867e-06|[-1.2748e-05, -7.4098e-06]|-6.0349e-06|36|
|harmonic_dc-fista_dc|nonmyo_nmse_contrib|36|-8.2507e-05|[-0.00012369, -5.2382e-05]|-5.6783e-05|34|
|harmonic-fista|psnr_roi|36|+0.46851|[0.31902, 0.63674]|+0.27956|35|
|harmonic-fista|psnr_full|36|+0.31781|[0.2523, 0.3919]|+0.24578|36|
|harmonic-fista|ssim_roi|36|+0.011745|[0.0090166, 0.014674]|+0.0094784|34|
|harmonic-fista|xt_ssim|36|+0.016525|[0.009215, 0.024007]|+0.012988|30|
|harmonic-fista|hfen_roi|36|-0.018389|[-0.023892, -0.013231]|-0.013292|33|
|harmonic-fista|anat_heart_psnr_db|36|+0.68356|[0.55485, 0.81332]|+0.68576|35|
|harmonic-fista|anat_myo_psnr_db|36|+0.77575|[0.67557, 0.87452]|+0.78991|36|
|harmonic-fista|anat_lv_psnr_db|36|+0.75303|[0.64048, 0.87492]|+0.73741|35|
|harmonic-fista|weak_nmse_contrib|36|+1.4867e-05|[9.7002e-06, 2.0362e-05]|+1.0924e-05|5|
|harmonic-fista|other_nmse_contrib|36|-0.00010598|[-0.00014994, -7.2751e-05]|-7.7561e-05|36|
|harmonic-fista|myo_hfen|36|-0.014769|[-0.02213, -0.0087467]|-0.009508|31|
|harmonic-fista|myo_nmse_contrib|36|-1.247e-05|[-1.5925e-05, -9.2859e-06]|-7.5879e-06|36|
|harmonic-fista|nonmyo_nmse_contrib|36|-7.8645e-05|[-0.00012093, -4.7641e-05]|-4.6865e-05|34|
|harmonic-fista|sense_psnr_roi|36|+1.0985|[0.89605, 1.3224]|+0.87463|36|
|harmonic-fista|sense_hfen_roi|36|-0.018023|[-0.023435, -0.012891]|-0.013821|32|
|harmonic-fista|sense_xt_ssim|36|+0.02283|[0.016044, 0.029468]|+0.017495|32|
|harmonic-fista|complex_psnr|36|+1.2176|[1.0319, 1.4216]|+1.0471|36|
|harmonic-fista|dynamic_complex_psnr|36|+1.0262|[0.84111, 1.2205]|+0.84496|35|
|harmonic-fista|val_k_res|36|-0.030153|[-0.04169, -0.019751]|-0.016542|33|
|harmonic-fista|train_residual|36|-0.00074306|[-0.00087972, -0.00060828]|-0.00079852|34|
|harmonic-fista|myo_sense_psnr|36|+1.0264|[0.86302, 1.2208]|+0.94525|36|
|harmonic-fista|myo_sense_hfen|36|-0.01007|[-0.01661, -0.0044895]|-0.00676|27|
|harmonic-fista|mean_dice_edes|36|-0.0031165|[-0.0079834, 0.00070436]|-0.00040937|16|
|harmonic-fista|lv_dice_edes|36|-0.0053915|[-0.011639, -0.00070106]|-0.0015191|16|
|harmonic-fista|myo_dice_edes|36|-0.0013895|[-0.0068796, 0.0041928]|-0.00024635|17|
|harmonic-fista|rv_dice_edes|30|-3.3235e-05|[-0.0022151, 0.002406]|-0.00098403|13|
|harmonic-fista|lv_myo_hd95_mm|36|+0.49641|[-0.036721, 1.2974]|+0|5|
|harmonic-fista|lv_hd95_mm|36|+0.46738|[-0.038933, 1.2122]|+0|4|
|harmonic-fista|myo_hd95_mm|36|+0.52543|[-0.053116, 1.3725]|+0|5|
|harmonic-fista|rv_hd95_mm|30|-0.074329|[-0.28672, 0.06028]|+0|4|
|harmonic-fista|abs_lv_fac_err_auto_pp|36|+0.93965|[-0.99097, 2.9905]|+0.50824|12|
|harmonic-fista|abs_lv_fac_err_oracle_pp|36|+3.0823|[0.83372, 6.0587]|+0.8901|11|
|fista-prompt|psnr_roi|36|-1.9724|[-2.7219, -1.2119]|-2.1127|8|
|fista-prompt|psnr_full|36|-2.1462|[-3.1139, -1.1357]|-2.9783|8|
|fista-prompt|ssim_roi|36|-0.051084|[-0.061349, -0.041245]|-0.050028|0|
|fista-prompt|xt_ssim|36|-0.060058|[-0.074861, -0.045222]|-0.060015|2|
|fista-prompt|hfen_roi|36|-0.0016005|[-0.020164, 0.015662]|+0.016592|12|
|fista-prompt|anat_heart_psnr_db|36|-1.2364|[-1.922, -0.55869]|-1.4585|11|
|fista-prompt|anat_myo_psnr_db|36|-2.6543|[-3.5549, -1.7911]|-2.3367|6|
|fista-prompt|anat_lv_psnr_db|36|-0.35108|[-1.0564, 0.36063]|-0.82435|14|
|fista-prompt|mean_dice_edes|36|+0.0044661|[-0.0061048, 0.015669]|+0.0010265|18|
|fista-prompt|lv_dice_edes|36|+0.0018638|[-0.0042653, 0.00965]|-0.0015421|17|
|fista-prompt|myo_dice_edes|36|+0.005377|[-0.0064122, 0.018952]|-0.00085309|18|
|fista-prompt|rv_dice_edes|30|+0.0024378|[-0.018426, 0.020056]|+0.00276|18|
|fista-prompt|lv_myo_hd95_mm|36|-0.57798|[-1.407, -0.018371]|+0|10|
|fista-prompt|lv_hd95_mm|36|-0.46634|[-1.1978, 0.022775]|+0|6|
|fista-prompt|myo_hd95_mm|36|-0.68962|[-1.6206, -0.046545]|+0|10|
|fista-prompt|rv_hd95_mm|30|-0.023663|[-0.5971, 0.75544]|+0|10|
|fista-prompt|abs_lv_fac_err_auto_pp|36|+0.67562|[-1.7393, 2.993]|+1.0014|12|
|fista-prompt|abs_lv_fac_err_oracle_pp|36|-1.0467|[-4.2556, 1.3364]|+0.93185|12|
|fista_dc-fista|psnr_roi|36|+0.95544|[0.80823, 1.0913]|+1.081|36|
|fista_dc-fista|psnr_full|36|+2.2792|[2.0592, 2.4793]|+2.5185|36|
|fista_dc-fista|ssim_roi|36|+0.025386|[0.020622, 0.030022]|+0.025329|36|
|fista_dc-fista|xt_ssim|36|+0.023235|[0.01797, 0.028464]|+0.021027|35|
|fista_dc-fista|hfen_roi|36|-0.011662|[-0.013975, -0.0094348]|-0.011936|36|
|fista_dc-fista|anat_heart_psnr_db|36|+0.46497|[0.38533, 0.54492]|+0.4668|36|
|fista_dc-fista|anat_myo_psnr_db|36|+0.6393|[0.52299, 0.75827]|+0.67162|36|
|fista_dc-fista|anat_lv_psnr_db|36|+0.27208|[0.22715, 0.31908]|+0.25834|36|
|fista_dc-fista|weak_nmse_contrib|36|-8.4624e-05|[-0.00010836, -6.1143e-05]|-7.3258e-05|36|
|fista_dc-fista|other_nmse_contrib|36|-0.00013092|[-0.00015894, -0.00010382]|-0.00013287|36|
|fista_dc-fista|myo_hfen|36|-0.011241|[-0.013635, -0.0090614]|-0.010204|36|
|fista_dc-fista|myo_nmse_contrib|36|-1.1238e-05|[-1.4941e-05, -7.9159e-06]|-5.8202e-06|36|
|fista_dc-fista|nonmyo_nmse_contrib|36|-0.00020431|[-0.00025011, -0.00015938]|-0.00020433|36|
|fista_expected-fista_dc|psnr_roi|36|+2.2824|[1.829, 2.7399]|+2.3704|35|
|fista_expected-fista_dc|psnr_full|36|+5.8844|[4.9698, 6.7496]|+6.7067|36|
|fista_expected-fista_dc|ssim_roi|36|+0.026594|[0.021738, 0.031445]|+0.027845|35|
|fista_expected-fista_dc|xt_ssim|36|+0.025821|[0.02027, 0.031262]|+0.025151|34|
|fista_expected-fista_dc|hfen_roi|36|-0.011469|[-0.013439, -0.0095032]|-0.011083|36|
|fista_expected-fista_dc|anat_heart_psnr_db|36|+1.0972|[0.8723, 1.3293]|+0.97751|36|
|fista_expected-fista_dc|anat_myo_psnr_db|36|+1.991|[1.4899, 2.515]|+1.9557|32|
|fista_expected-fista_dc|anat_lv_psnr_db|36|+0.61687|[0.5067, 0.73451]|+0.58027|36|
|fista_expected-fista_dc|weak_nmse_contrib|36|-9.2529e-05|[-0.00012024, -6.5424e-05]|-7.9416e-05|33|
|fista_expected-fista_dc|other_nmse_contrib|36|-0.00024045|[-0.00029572, -0.00018634]|-0.00024576|36|
|fista_expected-fista_dc|myo_hfen|36|-0.016774|[-0.021158, -0.013131]|-0.014838|35|
|fista_expected-fista_dc|myo_nmse_contrib|36|-2.3011e-05|[-3.1035e-05, -1.5641e-05]|-1.09e-05|31|
|fista_expected-fista_dc|nonmyo_nmse_contrib|36|-0.00030997|[-0.00038262, -0.00023947]|-0.00030147|35|
|harmonic_dc-prompt|psnr_roi|36|-0.45862|[-1.1811, 0.27514]|-0.30077|16|
|harmonic_dc-prompt|psnr_full|36|+0.41905|[-0.44662, 1.3342]|-0.33176|16|
|harmonic_dc-prompt|ssim_roi|36|-0.013168|[-0.019677, -0.0069475]|-0.010273|11|
|harmonic_dc-prompt|xt_ssim|36|-0.019322|[-0.030392, -0.0079927]|-0.02137|11|
|harmonic_dc-prompt|hfen_roi|36|-0.029461|[-0.046724, -0.013745]|-0.0037732|21|
|harmonic_dc-prompt|anat_heart_psnr_db|36|-0.10771|[-0.71134, 0.49133]|-0.4262|17|
|harmonic_dc-prompt|anat_myo_psnr_db|36|-1.2926|[-2.0953, -0.54078]|-0.90584|10|
|harmonic_dc-prompt|anat_lv_psnr_db|36|+0.62759|[-0.026991, 1.289]|+0.068965|18|
|harmonic-prompt|psnr_roi|36|-1.5039|[-2.3003, -0.6882]|-1.7336|12|
|harmonic-prompt|psnr_full|36|-1.8284|[-2.8223, -0.76853]|-2.7006|9|
|harmonic-prompt|ssim_roi|36|-0.039338|[-0.049505, -0.029482]|-0.043011|4|
|harmonic-prompt|xt_ssim|36|-0.043532|[-0.058606, -0.028091]|-0.043545|8|
|harmonic-prompt|hfen_roi|36|-0.01999|[-0.037062, -0.0043633]|+0.0050163|17|
|harmonic-prompt|anat_heart_psnr_db|36|-0.55279|[-1.2066, 0.092173]|-0.89535|15|
|harmonic-prompt|anat_myo_psnr_db|36|-1.8785|[-2.7495, -1.0539]|-1.8932|7|
|harmonic-prompt|anat_lv_psnr_db|36|+0.40195|[-0.27332, 1.0808]|-0.13424|17|
|harmonic-prompt|mean_dice_edes|36|+0.0013496|[-0.0067386, 0.0093906]|-0.00037256|17|
|harmonic-prompt|lv_dice_edes|36|-0.0035277|[-0.0070359, 0.00011314]|-0.004191|14|
|harmonic-prompt|myo_dice_edes|36|+0.0039875|[-0.0060373, 0.01462]|+0.0013919|18|
|harmonic-prompt|rv_dice_edes|30|+0.0024045|[-0.016797, 0.019881]|+0.0026724|15|
|harmonic-prompt|lv_myo_hd95_mm|36|-0.081572|[-0.16075, -0.011434]|+0|11|
|harmonic-prompt|lv_hd95_mm|36|+0.0010419|[-0.099057, 0.094197]|+0|5|
|harmonic-prompt|myo_hd95_mm|36|-0.16419|[-0.29377, -0.048204]|+0|11|
|harmonic-prompt|rv_hd95_mm|30|-0.097992|[-0.59438, 0.48582]|+0|9|
|harmonic-prompt|abs_lv_fac_err_auto_pp|36|+1.6153|[0.85239, 2.3715]|+1.4384|8|
|harmonic-prompt|abs_lv_fac_err_oracle_pp|36|+2.0356|[1.1401, 2.9706]|+1.8876|7|

### nondev (n=34)

|Сравнение|Метрика|n|Δ|95% ДИ|Медиана Δ|Побед|
|---|---|---:|---:|---|---:|---:|
|harmonic_expected-prompt|psnr_roi|34|+2.2348|[1.6077, 2.9319]|+1.8933|32|
|harmonic_expected-prompt|psnr_full|34|+7.0162|[6.3812, 7.6808]|+6.7559|34|
|harmonic_expected-prompt|ssim_roi|34|+0.012941|[0.0077486, 0.018131]|+0.010695|25|
|harmonic_expected-prompt|xt_ssim|34|+0.006144|[-0.0044755, 0.016571]|+0.0033362|18|
|harmonic_expected-prompt|hfen_roi|34|-0.037448|[-0.056304, -0.020869]|-0.012703|26|
|harmonic_expected-prompt|anat_heart_psnr_db|34|+1.1329|[0.61427, 1.6602]|+1.0942|24|
|harmonic_expected-prompt|anat_myo_psnr_db|34|+0.75302|[0.081036, 1.4135]|+0.45969|20|
|harmonic_expected-prompt|anat_lv_psnr_db|34|+1.3551|[0.76031, 1.9746]|+0.75787|25|
|fista_expected-prompt|psnr_roi|34|+1.2084|[0.54855, 1.9401]|+0.89907|21|
|fista_expected-prompt|psnr_full|34|+6.0148|[5.3414, 6.7081]|+5.6733|34|
|fista_expected-prompt|ssim_roi|34|+0.00035385|[-0.005876, 0.0065192]|-0.00069265|17|
|fista_expected-prompt|xt_ssim|34|-0.011827|[-0.023693, 0.00033419]|-0.011661|15|
|fista_expected-prompt|hfen_roi|34|-0.022256|[-0.042147, -0.0041434]|+0.00075941|16|
|fista_expected-prompt|anat_heart_psnr_db|34|+0.27058|[-0.31833, 0.87939]|+0.039999|17|
|fista_expected-prompt|anat_myo_psnr_db|34|-0.083281|[-0.83277, 0.66307]|-0.29755|16|
|fista_expected-prompt|anat_lv_psnr_db|34|+0.49259|[-0.17113, 1.1625]|+0.019555|18|
|harmonic_expected-fista_expected|psnr_roi|34|+1.0264|[0.81638, 1.264]|+0.83895|34|
|harmonic_expected-fista_expected|psnr_full|34|+1.0014|[0.82413, 1.1922]|+0.83123|34|
|harmonic_expected-fista_expected|ssim_roi|34|+0.012587|[0.010484, 0.014866]|+0.013826|34|
|harmonic_expected-fista_expected|xt_ssim|34|+0.017971|[0.012697, 0.02362]|+0.014872|32|
|harmonic_expected-fista_expected|hfen_roi|34|-0.015192|[-0.020973, -0.009937]|-0.010614|27|
|harmonic_expected-fista_expected|anat_heart_psnr_db|34|+0.86233|[0.68176, 1.0519]|+0.82273|33|
|harmonic_expected-fista_expected|anat_myo_psnr_db|34|+0.8363|[0.68492, 1.0072]|+0.75867|34|
|harmonic_expected-fista_expected|anat_lv_psnr_db|34|+0.86246|[0.70569, 1.0338]|+0.89693|33|
|harmonic_expected-fista_expected|weak_nmse_contrib|34|-1.572e-06|[-2.5307e-06, -7.9326e-07]|-6.286e-07|33|
|harmonic_expected-fista_expected|other_nmse_contrib|34|-0.00010584|[-0.00014839, -7.3415e-05]|-7.5533e-05|33|
|harmonic_expected-fista_expected|myo_hfen|34|-0.0054314|[-0.011595, -0.00021999]|-0.0025222|21|
|harmonic_expected-fista_expected|myo_nmse_contrib|34|-7.1007e-06|[-9.2707e-06, -5.1246e-06]|-4.9489e-06|34|
|harmonic_expected-fista_expected|nonmyo_nmse_contrib|34|-0.00010031|[-0.00014115, -6.9334e-05]|-6.9524e-05|34|
|harmonic_dc-fista_dc|psnr_roi|34|+0.57675|[0.41136, 0.76971]|+0.35947|32|
|harmonic_dc-fista_dc|psnr_full|34|+0.29465|[0.19314, 0.41091]|+0.13411|34|
|harmonic_dc-fista_dc|ssim_roi|34|+0.012824|[0.010451, 0.015394]|+0.01154|34|
|harmonic_dc-fista_dc|xt_ssim|34|+0.01819|[0.012062, 0.024801]|+0.014762|29|
|harmonic_dc-fista_dc|hfen_roi|34|-0.016937|[-0.022866, -0.011625]|-0.012248|29|
|harmonic_dc-fista_dc|anat_heart_psnr_db|34|+0.67634|[0.53787, 0.81625]|+0.66639|33|
|harmonic_dc-fista_dc|anat_myo_psnr_db|34|+0.72806|[0.62438, 0.83311]|+0.77152|34|
|harmonic_dc-fista_dc|anat_lv_psnr_db|34|+0.71445|[0.59285, 0.84162]|+0.70285|33|
|harmonic_dc-fista_dc|weak_nmse_contrib|34|+6.0754e-06|[3.7526e-06, 8.5396e-06]|+4.2488e-06|4|
|harmonic_dc-fista_dc|other_nmse_contrib|34|-0.00010234|[-0.00014663, -6.8887e-05]|-7.3349e-05|33|
|harmonic_dc-fista_dc|myo_hfen|34|-0.010763|[-0.017638, -0.0050671]|-0.0049072|26|
|harmonic_dc-fista_dc|myo_nmse_contrib|34|-1.0248e-05|[-1.3107e-05, -7.5468e-06]|-6.5745e-06|34|
|harmonic_dc-fista_dc|nonmyo_nmse_contrib|34|-8.6015e-05|[-0.0001291, -5.4554e-05]|-5.7362e-05|32|
|harmonic-fista|psnr_roi|34|+0.48268|[0.32433, 0.66547]|+0.27956|33|
|harmonic-fista|psnr_full|34|+0.32248|[0.25569, 0.40194]|+0.25325|34|
|harmonic-fista|ssim_roi|34|+0.011974|[0.009086, 0.015028]|+0.0094784|32|
|harmonic-fista|xt_ssim|34|+0.017123|[0.0094762, 0.025039]|+0.013583|28|
|harmonic-fista|hfen_roi|34|-0.019006|[-0.024971, -0.013602]|-0.01494|31|
|harmonic-fista|anat_heart_psnr_db|34|+0.6932|[0.55908, 0.83049]|+0.694|33|
|harmonic-fista|anat_myo_psnr_db|34|+0.77771|[0.67214, 0.88372]|+0.83591|34|
|harmonic-fista|anat_lv_psnr_db|34|+0.75842|[0.63739, 0.88587]|+0.7624|33|
|harmonic-fista|weak_nmse_contrib|34|+1.5389e-05|[1.021e-05, 2.1198e-05]|+1.2045e-05|5|
|harmonic-fista|other_nmse_contrib|34|-0.00010992|[-0.00015543, -7.5323e-05]|-7.9675e-05|34|
|harmonic-fista|myo_hfen|34|-0.015457|[-0.023152, -0.0091988]|-0.0097835|29|
|harmonic-fista|myo_nmse_contrib|34|-1.2755e-05|[-1.6335e-05, -9.3905e-06]|-7.5879e-06|34|
|harmonic-fista|nonmyo_nmse_contrib|34|-8.1776e-05|[-0.00012646, -4.9696e-05]|-4.9101e-05|32|
|harmonic-fista|sense_psnr_roi|34|+1.1213|[0.90716, 1.3618]|+0.92026|34|
|harmonic-fista|sense_hfen_roi|34|-0.018668|[-0.024575, -0.013334]|-0.014138|30|
|harmonic-fista|sense_xt_ssim|34|+0.02363|[0.016713, 0.030925]|+0.019812|30|
|harmonic-fista|complex_psnr|34|+1.2331|[1.0351, 1.4543]|+1.0686|34|
|harmonic-fista|dynamic_complex_psnr|34|+1.0503|[0.85339, 1.261]|+0.85556|33|
|harmonic-fista|val_k_res|34|-0.03046|[-0.042488, -0.019482]|-0.016542|31|
|harmonic-fista|train_residual|34|-0.00073806|[-0.00088127, -0.0005944]|-0.00075597|32|
|harmonic-fista|myo_sense_psnr|34|+1.0446|[0.87396, 1.2456]|+0.9739|34|
|harmonic-fista|myo_sense_hfen|34|-0.010777|[-0.017697, -0.0049862]|-0.0074202|26|
|harmonic-fista|mean_dice_edes|34|-0.0028336|[-0.0079393, 0.0012333]|-0.00023007|16|
|harmonic-fista|lv_dice_edes|34|-0.0052133|[-0.011815, -0.00034087]|-0.00086536|16|
|harmonic-fista|myo_dice_edes|34|-0.0010831|[-0.0068393, 0.0047868]|+6.4836e-05|17|
|harmonic-fista|rv_dice_edes|29|+0.00019364|[-0.0019871, 0.002673]|-0.00093295|13|
|harmonic-fista|lv_myo_hd95_mm|34|+0.5227|[-0.039107, 1.3729]|+0|5|
|harmonic-fista|lv_hd95_mm|34|+0.48905|[-0.045303, 1.2759]|+0|4|
|harmonic-fista|myo_hd95_mm|34|+0.55634|[-0.055604, 1.4606]|+0|5|
|harmonic-fista|rv_hd95_mm|29|-0.076892|[-0.29961, 0.061516]|+0|4|
|harmonic-fista|abs_lv_fac_err_auto_pp|34|+0.94058|[-1.1228, 3.1337]|+0.48001|12|
|harmonic-fista|abs_lv_fac_err_oracle_pp|34|+3.187|[0.82549, 6.2957]|+0.83688|11|
|fista-prompt|psnr_roi|34|-1.994|[-2.7761, -1.1835]|-2.1127|8|
|fista-prompt|psnr_full|34|-2.1456|[-3.1528, -1.0518]|-3.0129|8|
|fista-prompt|ssim_roi|34|-0.051527|[-0.062156, -0.04111]|-0.053533|0|
|fista-prompt|xt_ssim|34|-0.060778|[-0.07574, -0.045572]|-0.060015|2|
|fista-prompt|hfen_roi|34|+0.00054028|[-0.019087, 0.018314]|+0.019651|10|
|fista-prompt|anat_heart_psnr_db|34|-1.273|[-1.9882, -0.54426]|-1.5144|10|
|fista-prompt|anat_myo_psnr_db|34|-2.73|[-3.6568, -1.7952]|-2.5384|6|
|fista-prompt|anat_lv_psnr_db|34|-0.39121|[-1.1207, 0.35685]|-0.82435|13|
|fista-prompt|mean_dice_edes|34|+0.0042354|[-0.0069749, 0.015954]|-0.0022311|16|
|fista-prompt|lv_dice_edes|34|+0.0019059|[-0.0046697, 0.010095]|-0.0015421|16|
|fista-prompt|myo_dice_edes|34|+0.0050665|[-0.0076072, 0.019231]|-0.0046546|16|
|fista-prompt|rv_dice_edes|29|+0.0020972|[-0.019563, 0.020214]|+0.0024674|17|
|fista-prompt|lv_myo_hd95_mm|34|-0.60805|[-1.4876, -0.01794]|+0|9|
|fista-prompt|lv_hd95_mm|34|-0.49853|[-1.2777, 0.017453]|+0|6|
|fista-prompt|myo_hd95_mm|34|-0.71757|[-1.7009, -0.039462]|+0|9|
|fista-prompt|rv_hd95_mm|29|-0.024479|[-0.61812, 0.79103]|+0|10|
|fista-prompt|abs_lv_fac_err_auto_pp|34|+0.37913|[-2.1005, 2.8013]|+0.79148|12|
|fista-prompt|abs_lv_fac_err_oracle_pp|34|-1.3765|[-4.6797, 1.1204]|+0.6967|12|
|fista_dc-fista|psnr_roi|34|+0.94409|[0.79432, 1.0839]|+1.081|34|
|fista_dc-fista|psnr_full|34|+2.2732|[2.0348, 2.4832]|+2.5185|34|
|fista_dc-fista|ssim_roi|34|+0.025353|[0.020622, 0.030083]|+0.025329|34|
|fista_dc-fista|xt_ssim|34|+0.023142|[0.017991, 0.028415]|+0.021027|33|
|fista_dc-fista|hfen_roi|34|-0.011307|[-0.01362, -0.009077]|-0.011662|34|
|fista_dc-fista|anat_heart_psnr_db|34|+0.45409|[0.37217, 0.53367]|+0.43919|34|
|fista_dc-fista|anat_myo_psnr_db|34|+0.63718|[0.51343, 0.75722]|+0.67162|34|
|fista_dc-fista|anat_lv_psnr_db|34|+0.26594|[0.2198, 0.31405]|+0.23228|34|
|fista_dc-fista|weak_nmse_contrib|34|-8.6361e-05|[-0.00011186, -6.2137e-05]|-8.3685e-05|34|
|fista_dc-fista|other_nmse_contrib|34|-0.00013374|[-0.00016286, -0.00010544]|-0.0001352|34|
|fista_dc-fista|myo_hfen|34|-0.011053|[-0.013515, -0.0087625]|-0.0097912|34|
|fista_dc-fista|myo_nmse_contrib|34|-1.1492e-05|[-1.535e-05, -7.8929e-06]|-5.2007e-06|34|
|fista_dc-fista|nonmyo_nmse_contrib|34|-0.00020861|[-0.00025619, -0.00016137]|-0.00024609|34|
|fista_expected-fista_dc|psnr_roi|34|+2.2583|[1.7899, 2.7258]|+2.3704|33|
|fista_expected-fista_dc|psnr_full|34|+5.8872|[4.9104, 6.795]|+6.8775|34|
|fista_expected-fista_dc|ssim_roi|34|+0.026528|[0.021613, 0.031459]|+0.027845|33|
|fista_expected-fista_dc|xt_ssim|34|+0.025809|[0.020353, 0.031158]|+0.025151|32|
|fista_expected-fista_dc|hfen_roi|34|-0.011489|[-0.013526, -0.0094722]|-0.011083|34|
|fista_expected-fista_dc|anat_heart_psnr_db|34|+1.0895|[0.8526, 1.3206]|+0.97751|34|
|fista_expected-fista_dc|anat_myo_psnr_db|34|+2.0095|[1.4778, 2.539]|+1.9557|30|
|fista_expected-fista_dc|anat_lv_psnr_db|34|+0.61786|[0.50075, 0.738]|+0.58027|34|
|fista_expected-fista_dc|weak_nmse_contrib|34|-9.4276e-05|[-0.00012364, -6.6327e-05]|-8.4123e-05|31|
|fista_expected-fista_dc|other_nmse_contrib|34|-0.00024633|[-0.0003039, -0.00018966]|-0.00026135|34|
|fista_expected-fista_dc|myo_hfen|34|-0.017372|[-0.021817, -0.013681]|-0.01501|34|
|fista_expected-fista_dc|myo_nmse_contrib|34|-2.3615e-05|[-3.201e-05, -1.5699e-05]|-1.09e-05|29|
|fista_expected-fista_dc|nonmyo_nmse_contrib|34|-0.00031699|[-0.00039201, -0.0002428]|-0.00035397|33|
|harmonic_dc-prompt|psnr_roi|34|-0.47319|[-1.2259, 0.31607]|-0.30077|15|
|harmonic_dc-prompt|psnr_full|34|+0.42218|[-0.48022, 1.4093]|-0.33176|15|
|harmonic_dc-prompt|ssim_roi|34|-0.01335|[-0.020145, -0.0066971]|-0.010273|11|
|harmonic_dc-prompt|xt_ssim|34|-0.019446|[-0.031276, -0.0076898]|-0.02137|10|
|harmonic_dc-prompt|hfen_roi|34|-0.027704|[-0.045939, -0.011586]|-0.0016238|19|
|harmonic_dc-prompt|anat_heart_psnr_db|34|-0.14259|[-0.78392, 0.50687]|-0.46053|16|
|harmonic_dc-prompt|anat_myo_psnr_db|34|-1.3647|[-2.1836, -0.5446]|-1.0733|9|
|harmonic_dc-prompt|anat_lv_psnr_db|34|+0.58918|[-0.084261, 1.2797]|+0.068965|17|
|harmonic-prompt|psnr_roi|34|-1.5114|[-2.3457, -0.63965]|-1.7336|12|
|harmonic-prompt|psnr_full|34|-1.8232|[-2.8689, -0.67135]|-2.706|9|
|harmonic-prompt|ssim_roi|34|-0.039553|[-0.050171, -0.029214]|-0.043011|4|
|harmonic-prompt|xt_ssim|34|-0.043655|[-0.059276, -0.027894]|-0.043545|7|
|harmonic-prompt|hfen_roi|34|-0.018466|[-0.036819, -0.0021216]|+0.0086098|15|
|harmonic-prompt|anat_heart_psnr_db|34|-0.57983|[-1.2706, 0.1211]|-0.89535|14|
|harmonic-prompt|anat_myo_psnr_db|34|-1.9523|[-2.8486, -1.0517]|-1.9892|7|
|harmonic-prompt|anat_lv_psnr_db|34|+0.36721|[-0.32823, 1.08]|-0.13424|16|
|harmonic-prompt|mean_dice_edes|34|+0.0014018|[-0.0072504, 0.0099174]|-0.00037256|16|
|harmonic-prompt|lv_dice_edes|34|-0.0033075|[-0.0071125, 0.00052874]|-0.0031418|14|
|harmonic-prompt|myo_dice_edes|34|+0.0039834|[-0.0063335, 0.014912]|+0.0013919|17|
|harmonic-prompt|rv_dice_edes|29|+0.0022908|[-0.017944, 0.020347]|-0.00035701|14|
|harmonic-prompt|lv_myo_hd95_mm|34|-0.085352|[-0.168, -0.013261]|+0|10|
|harmonic-prompt|lv_hd95_mm|34|-0.0094753|[-0.11316, 0.088793]|+0|5|
|harmonic-prompt|myo_hd95_mm|34|-0.16123|[-0.29941, -0.04012]|+0|10|
|harmonic-prompt|rv_hd95_mm|29|-0.10137|[-0.61675, 0.51261]|+0|9|
|harmonic-prompt|abs_lv_fac_err_auto_pp|34|+1.3197|[0.63878, 1.9759]|+1.3647|8|
|harmonic-prompt|abs_lv_fac_err_oracle_pp|34|+1.8105|[0.93561, 2.7341]|+1.7881|7|

### unseen_by_3h (n=32)

|Сравнение|Метрика|n|Δ|95% ДИ|Медиана Δ|Побед|
|---|---|---:|---:|---|---:|---:|
|harmonic_expected-prompt|psnr_roi|32|+2.3057|[1.6471, 3.0253]|+2.23|30|
|harmonic_expected-prompt|psnr_full|32|+7.1369|[6.4525, 7.814]|+6.9453|32|
|harmonic_expected-prompt|ssim_roi|32|+0.013695|[0.0083113, 0.019071]|+0.013422|24|
|harmonic_expected-prompt|xt_ssim|32|+0.0060106|[-0.0051315, 0.01685]|+0.0033362|17|
|harmonic_expected-prompt|hfen_roi|32|-0.039618|[-0.059726, -0.021734]|-0.016713|25|
|harmonic_expected-prompt|anat_heart_psnr_db|32|+1.1943|[0.64382, 1.7434]|+1.1686|23|
|harmonic_expected-prompt|anat_myo_psnr_db|32|+0.83501|[0.12743, 1.5272]|+0.8401|20|
|harmonic_expected-prompt|anat_lv_psnr_db|32|+1.3949|[0.76187, 2.0487]|+0.75787|24|
|fista_expected-prompt|psnr_roi|32|+1.2866|[0.5815, 2.0365]|+1.0657|20|
|fista_expected-prompt|psnr_full|32|+6.1358|[5.4226, 6.8394]|+5.8312|32|
|fista_expected-prompt|ssim_roi|32|+0.0016463|[-0.0047571, 0.0079192]|+0.0011935|17|
|fista_expected-prompt|xt_ssim|32|-0.012665|[-0.024907, -0.00057302]|-0.011661|14|
|fista_expected-prompt|hfen_roi|32|-0.024613|[-0.045564, -0.0051076]|-0.0012354|16|
|fista_expected-prompt|anat_heart_psnr_db|32|+0.35584|[-0.27067, 0.98092]|+0.25941|17|
|fista_expected-prompt|anat_myo_psnr_db|32|-0.0055742|[-0.7984, 0.75]|+0.041528|16|
|fista_expected-prompt|anat_lv_psnr_db|32|+0.54073|[-0.15768, 1.2435]|+0.019555|17|
|harmonic_expected-fista_expected|psnr_roi|32|+1.0191|[0.79707, 1.2729]|+0.78992|32|
|harmonic_expected-fista_expected|psnr_full|32|+1.0011|[0.81404, 1.2052]|+0.83123|32|
|harmonic_expected-fista_expected|ssim_roi|32|+0.012049|[0.0099572, 0.014269]|+0.013069|32|
|harmonic_expected-fista_expected|xt_ssim|32|+0.018675|[0.013597, 0.02422]|+0.014872|31|
|harmonic_expected-fista_expected|hfen_roi|32|-0.015005|[-0.02099, -0.0094911]|-0.010614|25|
|harmonic_expected-fista_expected|anat_heart_psnr_db|32|+0.83843|[0.6557, 1.0352]|+0.77888|31|
|harmonic_expected-fista_expected|anat_myo_psnr_db|32|+0.84058|[0.68559, 1.0244]|+0.75867|32|
|harmonic_expected-fista_expected|anat_lv_psnr_db|32|+0.85421|[0.68692, 1.0444]|+0.8827|31|
|harmonic_expected-fista_expected|weak_nmse_contrib|32|-1.603e-06|[-2.6583e-06, -7.7114e-07]|-6.2396e-07|31|
|harmonic_expected-fista_expected|other_nmse_contrib|32|-8.8574e-05|[-0.00011312, -6.635e-05]|-7.2972e-05|31|
|harmonic_expected-fista_expected|myo_hfen|32|-0.0054713|[-0.011955, -3.4777e-05]|-0.0025222|20|
|harmonic_expected-fista_expected|myo_nmse_contrib|32|-6.5846e-06|[-8.7418e-06, -4.7052e-06]|-4.341e-06|32|
|harmonic_expected-fista_expected|nonmyo_nmse_contrib|32|-8.3592e-05|[-0.0001068, -6.2657e-05]|-6.7716e-05|32|
|harmonic_dc-fista_dc|psnr_roi|32|+0.55952|[0.38964, 0.75492]|+0.35947|30|
|harmonic_dc-fista_dc|psnr_full|32|+0.27289|[0.17695, 0.38517]|+0.13411|32|
|harmonic_dc-fista_dc|ssim_roi|32|+0.012259|[0.0099182, 0.014842]|+0.011165|32|
|harmonic_dc-fista_dc|xt_ssim|32|+0.01886|[0.012829, 0.025602]|+0.014762|28|
|harmonic_dc-fista_dc|hfen_roi|32|-0.016673|[-0.0228, -0.01106]|-0.011519|27|
|harmonic_dc-fista_dc|anat_heart_psnr_db|32|+0.64812|[0.50793, 0.78851]|+0.65972|31|
|harmonic_dc-fista_dc|anat_myo_psnr_db|32|+0.72037|[0.6124, 0.83186]|+0.73723|32|
|harmonic_dc-fista_dc|anat_lv_psnr_db|32|+0.7068|[0.5784, 0.84647]|+0.68601|31|
|harmonic_dc-fista_dc|weak_nmse_contrib|32|+5.937e-06|[3.5748e-06, 8.4602e-06]|+4.2488e-06|4|
|harmonic_dc-fista_dc|other_nmse_contrib|32|-8.4478e-05|[-0.00010976, -6.1665e-05]|-6.9885e-05|31|
|harmonic_dc-fista_dc|myo_hfen|32|-0.010743|[-0.018131, -0.0046428]|-0.0049072|24|
|harmonic_dc-fista_dc|myo_nmse_contrib|32|-9.4359e-06|[-1.2248e-05, -6.8583e-06]|-6.0349e-06|32|
|harmonic_dc-fista_dc|nonmyo_nmse_contrib|32|-6.9105e-05|[-9.2257e-05, -4.8559e-05]|-5.6783e-05|30|
|harmonic-fista|psnr_roi|32|+0.46062|[0.30276, 0.64503]|+0.27832|31|
|harmonic-fista|psnr_full|32|+0.30225|[0.24127, 0.37431]|+0.24522|32|
|harmonic-fista|ssim_roi|32|+0.011265|[0.0084139, 0.014372]|+0.0087492|30|
|harmonic-fista|xt_ssim|32|+0.017632|[0.0099557, 0.02591]|+0.013583|27|
|harmonic-fista|hfen_roi|32|-0.018639|[-0.024848, -0.012936]|-0.013292|29|
|harmonic-fista|anat_heart_psnr_db|32|+0.66388|[0.52847, 0.79943]|+0.68576|31|
|harmonic-fista|anat_myo_psnr_db|32|+0.76884|[0.65878, 0.88198]|+0.78991|32|
|harmonic-fista|anat_lv_psnr_db|32|+0.74932|[0.62186, 0.88774]|+0.73741|31|
|harmonic-fista|weak_nmse_contrib|32|+1.5506e-05|[9.9652e-06, 2.1517e-05]|+1.2045e-05|5|
|harmonic-fista|other_nmse_contrib|32|-9.1162e-05|[-0.00011808, -6.7077e-05]|-7.7561e-05|32|
|harmonic-fista|myo_hfen|32|-0.015427|[-0.023691, -0.0086512]|-0.0096259|27|
|harmonic-fista|myo_nmse_contrib|32|-1.1793e-05|[-1.526e-05, -8.5709e-06]|-7.2014e-06|32|
|harmonic-fista|nonmyo_nmse_contrib|32|-6.3864e-05|[-8.7869e-05, -4.2896e-05]|-4.6865e-05|30|
|harmonic-fista|sense_psnr_roi|32|+1.1157|[0.88844, 1.3704]|+0.87463|32|
|harmonic-fista|sense_hfen_roi|32|-0.018481|[-0.024654, -0.012887]|-0.014138|28|
|harmonic-fista|sense_xt_ssim|32|+0.024411|[0.017695, 0.031889]|+0.019812|29|
|harmonic-fista|complex_psnr|32|+1.2373|[1.0289, 1.4716]|+1.0471|32|
|harmonic-fista|dynamic_complex_psnr|32|+1.0517|[0.84715, 1.2718]|+0.85556|31|
|harmonic-fista|val_k_res|32|-0.031586|[-0.043981, -0.019921]|-0.019363|29|
|harmonic-fista|train_residual|32|-0.00069996|[-0.00084335, -0.00055669]|-0.00070549|30|
|harmonic-fista|myo_sense_psnr|32|+1.0508|[0.87018, 1.2645]|+1.008|32|
|harmonic-fista|myo_sense_hfen|32|-0.010882|[-0.018234, -0.004767]|-0.0074202|25|
|harmonic-fista|mean_dice_edes|32|-0.0034112|[-0.008685, 0.00080944]|-0.00040937|15|
|harmonic-fista|lv_dice_edes|32|-0.0056857|[-0.012759, -0.00052445]|-0.0015191|15|
|harmonic-fista|myo_dice_edes|32|-0.001345|[-0.0073754, 0.0049813]|+6.4836e-05|16|
|harmonic-fista|rv_dice_edes|27|-0.00081214|[-0.0025065, 0.00090262]|-0.0010351|11|
|harmonic-fista|lv_myo_hd95_mm|32|+0.55537|[-0.043896, 1.4542]|+0|5|
|harmonic-fista|lv_hd95_mm|32|+0.51962|[-0.048017, 1.3513]|+0|4|
|harmonic-fista|myo_hd95_mm|32|+0.59111|[-0.061982, 1.5459]|+0|5|
|harmonic-fista|rv_hd95_mm|27|+0.0046489|[-0.045406, 0.05346]|+0|3|
|harmonic-fista|abs_lv_fac_err_auto_pp|32|+1.0189|[-1.1858, 3.3326]|+0.50824|11|
|harmonic-fista|abs_lv_fac_err_oracle_pp|32|+3.3879|[0.87098, 6.6811]|+0.83688|10|
|fista-prompt|psnr_roi|32|-1.9668|[-2.7551, -1.1267]|-2.1127|7|
|fista-prompt|psnr_full|32|-2.1775|[-3.1776, -1.0415]|-3.0129|7|
|fista-prompt|ssim_roi|32|-0.050975|[-0.06158, -0.040468]|-0.053533|0|
|fista-prompt|xt_ssim|32|-0.062125|[-0.076464, -0.047802]|-0.060015|1|
|fista-prompt|hfen_roi|32|-0.001647|[-0.022318, 0.017201]|+0.016592|10|
|fista-prompt|anat_heart_psnr_db|32|-1.2169|[-1.9529, -0.46202]|-1.5144|10|
|fista-prompt|anat_myo_psnr_db|32|-2.6984|[-3.6503, -1.7455]|-2.5384|6|
|fista-prompt|anat_lv_psnr_db|32|-0.3439|[-1.106, 0.43616]|-0.82435|12|
|fista-prompt|mean_dice_edes|32|+0.0078948|[-0.001742, 0.018952]|+0.001297|16|
|fista-prompt|lv_dice_edes|32|+0.0031053|[-0.0036977, 0.011592]|-3.6007e-05|16|
|fista-prompt|myo_dice_edes|32|+0.0071512|[-0.0059669, 0.021699]|-0.00064193|16|
|fista-prompt|rv_dice_edes|27|+0.010947|[-0.00018112, 0.024961]|+0.0030526|17|
|fista-prompt|lv_myo_hd95_mm|32|-0.64864|[-1.5755, -0.023213]|+0|9|
|fista-prompt|lv_hd95_mm|32|-0.52969|[-1.3512, 0.018594]|+0|6|
|fista-prompt|myo_hd95_mm|32|-0.76759|[-1.8066, -0.047369]|+0|9|
|fista-prompt|rv_hd95_mm|27|-0.36511|[-0.74583, -0.083105]|+0|10|
|fista-prompt|abs_lv_fac_err_auto_pp|32|+0.22534|[-2.353, 2.8418]|+0.64326|12|
|fista-prompt|abs_lv_fac_err_oracle_pp|32|-1.6434|[-5.0854, 0.99179]|+0.61808|12|
|fista_dc-fista|psnr_roi|32|+0.96172|[0.81249, 1.1017]|+1.081|32|
|fista_dc-fista|psnr_full|32|+2.3094|[2.071, 2.5123]|+2.5185|32|
|fista_dc-fista|ssim_roi|32|+0.02572|[0.020891, 0.03045]|+0.025329|32|
|fista_dc-fista|xt_ssim|32|+0.023283|[0.017939, 0.028621]|+0.021027|31|
|fista_dc-fista|hfen_roi|32|-0.011268|[-0.013547, -0.009025]|-0.011662|32|
|fista_dc-fista|anat_heart_psnr_db|32|+0.46252|[0.3821, 0.5457]|+0.43919|32|
|fista_dc-fista|anat_myo_psnr_db|32|+0.6466|[0.52231, 0.76918]|+0.67162|32|
|fista_dc-fista|anat_lv_psnr_db|32|+0.26669|[0.21986, 0.31602]|+0.23228|32|
|fista_dc-fista|weak_nmse_contrib|32|-8.5542e-05|[-0.00011097, -6.0768e-05]|-8.3685e-05|32|
|fista_dc-fista|other_nmse_contrib|32|-0.0001305|[-0.00015813, -0.00010251]|-0.0001352|32|
|fista_dc-fista|myo_hfen|32|-0.011105|[-0.013633, -0.0087215]|-0.0097912|32|
|fista_dc-fista|myo_nmse_contrib|32|-1.109e-05|[-1.4724e-05, -7.6589e-06]|-5.2007e-06|32|
|fista_dc-fista|nonmyo_nmse_contrib|32|-0.00020495|[-0.00025166, -0.00015746]|-0.00024609|32|
|fista_expected-fista_dc|psnr_roi|32|+2.2917|[1.8172, 2.7754]|+2.3704|31|
|fista_expected-fista_dc|psnr_full|32|+6.0039|[5.0098, 6.9041]|+6.8775|32|
|fista_expected-fista_dc|ssim_roi|32|+0.026901|[0.021827, 0.031821]|+0.027845|31|
|fista_expected-fista_dc|xt_ssim|32|+0.026178|[0.020512, 0.031658]|+0.025151|30|
|fista_expected-fista_dc|hfen_roi|32|-0.011698|[-0.013756, -0.0096671]|-0.011083|32|
|fista_expected-fista_dc|anat_heart_psnr_db|32|+1.1103|[0.87055, 1.3546]|+0.97751|32|
|fista_expected-fista_dc|anat_myo_psnr_db|32|+2.0462|[1.4995, 2.5899]|+1.9557|29|
|fista_expected-fista_dc|anat_lv_psnr_db|32|+0.61794|[0.50061, 0.73914]|+0.58027|32|
|fista_expected-fista_dc|weak_nmse_contrib|32|-9.2462e-05|[-0.00012162, -6.4512e-05]|-8.4123e-05|29|
|fista_expected-fista_dc|other_nmse_contrib|32|-0.00024051|[-0.00029622, -0.00018429]|-0.00026135|32|
|fista_expected-fista_dc|myo_hfen|32|-0.017651|[-0.022462, -0.013737]|-0.01501|32|
|fista_expected-fista_dc|myo_nmse_contrib|32|-2.2788e-05|[-3.0671e-05, -1.5267e-05]|-1.09e-05|28|
|fista_expected-fista_dc|nonmyo_nmse_contrib|32|-0.00031018|[-0.00038318, -0.00023568]|-0.00035397|31|
|harmonic_dc-prompt|psnr_roi|32|-0.44558|[-1.2069, 0.36141]|-0.30077|14|
|harmonic_dc-prompt|psnr_full|32|+0.40477|[-0.49395, 1.4206]|-0.33176|14|
|harmonic_dc-prompt|ssim_roi|32|-0.012996|[-0.020015, -0.0061791]|-0.010273|10|
|harmonic_dc-prompt|xt_ssim|32|-0.019982|[-0.031835, -0.0080302]|-0.02137|9|
|harmonic_dc-prompt|hfen_roi|32|-0.029588|[-0.049052, -0.012282]|-0.0016238|18|
|harmonic_dc-prompt|anat_heart_psnr_db|32|-0.1063|[-0.76855, 0.57056]|-0.46053|15|
|harmonic_dc-prompt|anat_myo_psnr_db|32|-1.3314|[-2.1776, -0.50539]|-1.0733|9|
|harmonic_dc-prompt|anat_lv_psnr_db|32|+0.62959|[-0.076415, 1.3501]|+0.068965|16|
|harmonic-prompt|psnr_roi|32|-1.5062|[-2.3525, -0.6187]|-1.7336|11|
|harmonic-prompt|psnr_full|32|-1.8752|[-2.9045, -0.69866]|-2.706|8|
|harmonic-prompt|ssim_roi|32|-0.03971|[-0.050238, -0.029255]|-0.043011|3|
|harmonic-prompt|xt_ssim|32|-0.044493|[-0.060559, -0.028755]|-0.043545|6|
|harmonic-prompt|hfen_roi|32|-0.020286|[-0.039737, -0.0028903]|+0.0086098|14|
|harmonic-prompt|anat_heart_psnr_db|32|-0.55307|[-1.2561, 0.16894]|-0.89535|13|
|harmonic-prompt|anat_myo_psnr_db|32|-1.9295|[-2.8522, -1.0255]|-1.9892|7|
|harmonic-prompt|anat_lv_psnr_db|32|+0.40541|[-0.32155, 1.153]|-0.13424|15|
|harmonic-prompt|mean_dice_edes|32|+0.0044836|[-0.0025574, 0.012143]|+0.0017553|16|
|harmonic-prompt|lv_dice_edes|32|-0.0025804|[-0.0065147, 0.0013186]|-0.0028659|14|
|harmonic-prompt|myo_dice_edes|32|+0.0058061|[-0.0052059, 0.01716]|+0.0060786|17|
|harmonic-prompt|rv_dice_edes|27|+0.010135|[-0.0017516, 0.024971]|+0.0059731|14|
|harmonic-prompt|lv_myo_hd95_mm|32|-0.093272|[-0.17825, -0.017666]|+0|10|
|harmonic-prompt|lv_hd95_mm|32|-0.010068|[-0.12122, 0.095091]|+0|5|
|harmonic-prompt|myo_hd95_mm|32|-0.17648|[-0.31785, -0.051295]|+0|10|
|harmonic-prompt|rv_hd95_mm|27|-0.36046|[-0.75683, -0.058052]|+0|9|
|harmonic-prompt|abs_lv_fac_err_auto_pp|32|+1.2442|[0.53119, 1.9267]|+1.3647|8|
|harmonic-prompt|abs_lv_fac_err_oracle_pp|32|+1.7445|[0.82064, 2.7126]|+1.7881|7|

### pilot (n=2)

|Сравнение|Метрика|n|Δ|95% ДИ|Медиана Δ|Побед|
|---|---|---:|---:|---|---:|---:|
|harmonic_expected-prompt|psnr_roi|2|+2.8425|—|+2.8425|2|
|harmonic_expected-prompt|psnr_full|2|+6.609|—|+6.609|2|
|harmonic_expected-prompt|ssim_roi|2|+0.017674|—|+0.017674|2|
|harmonic_expected-prompt|xt_ssim|2|+0.0093405|—|+0.0093405|2|
|harmonic_expected-prompt|hfen_roi|2|-0.068439|—|-0.068439|2|
|harmonic_expected-prompt|anat_heart_psnr_db|2|+1.8302|—|+1.8302|2|
|harmonic_expected-prompt|anat_myo_psnr_db|2|+1.4162|—|+1.4162|2|
|harmonic_expected-prompt|anat_lv_psnr_db|2|+2.0226|—|+2.0226|2|
|fista_expected-prompt|psnr_roi|2|+2.2346|—|+2.2346|2|
|fista_expected-prompt|psnr_full|2|+6.0619|—|+6.0619|2|
|fista_expected-prompt|ssim_roi|2|+0.010112|—|+0.010112|1|
|fista_expected-prompt|xt_ssim|2|+0.0030352|—|+0.0030352|2|
|fista_expected-prompt|hfen_roi|2|-0.066805|—|-0.066805|2|
|fista_expected-prompt|anat_heart_psnr_db|2|+1.2641|—|+1.2641|1|
|fista_expected-prompt|anat_myo_psnr_db|2|+0.98311|—|+0.98311|1|
|fista_expected-prompt|anat_lv_psnr_db|2|+1.3077|—|+1.3077|1|
|harmonic_expected-fista_expected|psnr_roi|2|+0.60789|—|+0.60789|2|
|harmonic_expected-fista_expected|psnr_full|2|+0.54708|—|+0.54708|2|
|harmonic_expected-fista_expected|ssim_roi|2|+0.0075614|—|+0.0075614|2|
|harmonic_expected-fista_expected|xt_ssim|2|+0.0063053|—|+0.0063053|2|
|harmonic_expected-fista_expected|hfen_roi|2|-0.0016333|—|-0.0016333|2|
|harmonic_expected-fista_expected|anat_heart_psnr_db|2|+0.5661|—|+0.5661|2|
|harmonic_expected-fista_expected|anat_myo_psnr_db|2|+0.4331|—|+0.4331|2|
|harmonic_expected-fista_expected|anat_lv_psnr_db|2|+0.71487|—|+0.71487|2|
|harmonic_expected-fista_expected|weak_nmse_contrib|2|-4.4171e-07|—|-4.4171e-07|2|
|harmonic_expected-fista_expected|other_nmse_contrib|2|-3.5127e-05|—|-3.5127e-05|2|
|harmonic_expected-fista_expected|myo_hfen|2|+0.0086785|—|+0.0086785|0|
|harmonic_expected-fista_expected|myo_nmse_contrib|2|-2.4537e-06|—|-2.4537e-06|2|
|harmonic_expected-fista_expected|nonmyo_nmse_contrib|2|-3.3115e-05|—|-3.3115e-05|2|
|harmonic_dc-fista_dc|psnr_roi|2|+0.24605|—|+0.24605|2|
|harmonic_dc-fista_dc|psnr_full|2|+0.14003|—|+0.14003|2|
|harmonic_dc-fista_dc|ssim_roi|2|+0.0075246|—|+0.0075246|2|
|harmonic_dc-fista_dc|xt_ssim|2|+0.0057639|—|+0.0057639|2|
|harmonic_dc-fista_dc|hfen_roi|2|-0.0036531|—|-0.0036531|2|
|harmonic_dc-fista_dc|anat_heart_psnr_db|2|+0.4484|—|+0.4484|2|
|harmonic_dc-fista_dc|anat_myo_psnr_db|2|+0.62617|—|+0.62617|2|
|harmonic_dc-fista_dc|anat_lv_psnr_db|2|+0.57287|—|+0.57287|2|
|harmonic_dc-fista_dc|weak_nmse_contrib|2|+3.317e-06|—|+3.317e-06|0|
|harmonic_dc-fista_dc|other_nmse_contrib|2|-3.1736e-05|—|-3.1736e-05|2|
|harmonic_dc-fista_dc|myo_hfen|2|+0.0041078|—|+0.0041078|0|
|harmonic_dc-fista_dc|myo_nmse_contrib|2|-5.5404e-06|—|-5.5404e-06|2|
|harmonic_dc-fista_dc|nonmyo_nmse_contrib|2|-2.2879e-05|—|-2.2879e-05|2|
|harmonic-fista|psnr_roi|2|+0.22749|—|+0.22749|2|
|harmonic-fista|psnr_full|2|+0.23829|—|+0.23829|2|
|harmonic-fista|ssim_roi|2|+0.007857|—|+0.007857|2|
|harmonic-fista|xt_ssim|2|+0.0063688|—|+0.0063688|2|
|harmonic-fista|hfen_roi|2|-0.0079019|—|-0.0079019|2|
|harmonic-fista|anat_heart_psnr_db|2|+0.51974|—|+0.51974|2|
|harmonic-fista|anat_myo_psnr_db|2|+0.74251|—|+0.74251|2|
|harmonic-fista|anat_lv_psnr_db|2|+0.66145|—|+0.66145|2|
|harmonic-fista|weak_nmse_contrib|2|+5.9895e-06|—|+5.9895e-06|0|
|harmonic-fista|other_nmse_contrib|2|-3.9049e-05|—|-3.9049e-05|2|
|harmonic-fista|myo_hfen|2|-0.0030701|—|-0.0030701|2|
|harmonic-fista|myo_nmse_contrib|2|-7.6317e-06|—|-7.6317e-06|2|
|harmonic-fista|nonmyo_nmse_contrib|2|-2.5428e-05|—|-2.5428e-05|2|
|harmonic-fista|sense_psnr_roi|2|+0.71018|—|+0.71018|2|
|harmonic-fista|sense_hfen_roi|2|-0.0070542|—|-0.0070542|2|
|harmonic-fista|sense_xt_ssim|2|+0.0092304|—|+0.0092304|2|
|harmonic-fista|complex_psnr|2|+0.95377|—|+0.95377|2|
|harmonic-fista|dynamic_complex_psnr|2|+0.61623|—|+0.61623|2|
|harmonic-fista|val_k_res|2|-0.024936|—|-0.024936|2|
|harmonic-fista|train_residual|2|-0.00082814|—|-0.00082814|2|
|harmonic-fista|myo_sense_psnr|2|+0.71665|—|+0.71665|2|
|harmonic-fista|myo_sense_hfen|2|+0.0019452|—|+0.0019452|1|
|harmonic-fista|mean_dice_edes|2|-0.0079257|—|-0.0079257|0|
|harmonic-fista|lv_dice_edes|2|-0.008421|—|-0.008421|0|
|harmonic-fista|myo_dice_edes|2|-0.0065975|—|-0.0065975|0|
|harmonic-fista|rv_dice_edes|1|-0.0066127|—|-0.0066127|0|
|harmonic-fista|lv_myo_hd95_mm|2|+0.049455|—|+0.049455|0|
|harmonic-fista|lv_hd95_mm|2|+0.098909|—|+0.098909|0|
|harmonic-fista|myo_hd95_mm|2|+0|—|+0|0|
|harmonic-fista|rv_hd95_mm|1|+0|—|+0|0|
|harmonic-fista|abs_lv_fac_err_auto_pp|2|+0.92386|—|+0.92386|0|
|harmonic-fista|abs_lv_fac_err_oracle_pp|2|+1.3028|—|+1.3028|0|
|fista-prompt|psnr_roi|2|-1.6051|—|-1.6051|0|
|fista-prompt|psnr_full|2|-2.1564|—|-2.1564|0|
|fista-prompt|ssim_roi|2|-0.043542|—|-0.043542|0|
|fista-prompt|xt_ssim|2|-0.047813|—|-0.047813|0|
|fista-prompt|hfen_roi|2|-0.037993|—|-0.037993|2|
|fista-prompt|anat_heart_psnr_db|2|-0.61284|—|-0.61284|1|
|fista-prompt|anat_myo_psnr_db|2|-1.3679|—|-1.3679|0|
|fista-prompt|anat_lv_psnr_db|2|+0.3312|—|+0.3312|1|
|fista-prompt|mean_dice_edes|2|+0.0083885|—|+0.0083885|2|
|fista-prompt|lv_dice_edes|2|+0.0011484|—|+0.0011484|1|
|fista-prompt|myo_dice_edes|2|+0.010655|—|+0.010655|2|
|fista-prompt|rv_dice_edes|1|+0.012315|—|+0.012315|1|
|fista-prompt|lv_myo_hd95_mm|2|-0.066768|—|-0.066768|1|
|fista-prompt|lv_hd95_mm|2|+0.080926|—|+0.080926|0|
|fista-prompt|myo_hd95_mm|2|-0.21446|—|-0.21446|1|
|fista-prompt|rv_hd95_mm|1|+0|—|+0|0|
|fista-prompt|abs_lv_fac_err_auto_pp|2|+5.7159|—|+5.7159|0|
|fista-prompt|abs_lv_fac_err_oracle_pp|2|+4.5604|—|+4.5604|0|
|fista_dc-fista|psnr_roi|2|+1.1483|—|+1.1483|2|
|fista_dc-fista|psnr_full|2|+2.3823|—|+2.3823|2|
|fista_dc-fista|ssim_roi|2|+0.025943|—|+0.025943|2|
|fista_dc-fista|xt_ssim|2|+0.024818|—|+0.024818|2|
|fista_dc-fista|hfen_roi|2|-0.017692|—|-0.017692|2|
|fista_dc-fista|anat_heart_psnr_db|2|+0.64982|—|+0.64982|2|
|fista_dc-fista|anat_myo_psnr_db|2|+0.67532|—|+0.67532|2|
|fista_dc-fista|anat_lv_psnr_db|2|+0.37654|—|+0.37654|2|
|fista_dc-fista|weak_nmse_contrib|2|-5.5094e-05|—|-5.5094e-05|2|
|fista_dc-fista|other_nmse_contrib|2|-8.3019e-05|—|-8.3019e-05|2|
|fista_dc-fista|myo_hfen|2|-0.014426|—|-0.014426|2|
|fista_dc-fista|myo_nmse_contrib|2|-6.9224e-06|—|-6.9224e-06|2|
|fista_dc-fista|nonmyo_nmse_contrib|2|-0.00013119|—|-0.00013119|2|
|fista_expected-fista_dc|psnr_roi|2|+2.6915|—|+2.6915|2|
|fista_expected-fista_dc|psnr_full|2|+5.836|—|+5.836|2|
|fista_expected-fista_dc|ssim_roi|2|+0.027711|—|+0.027711|2|
|fista_expected-fista_dc|xt_ssim|2|+0.02603|—|+0.02603|2|
|fista_expected-fista_dc|hfen_roi|2|-0.01112|—|-0.01112|2|
|fista_expected-fista_dc|anat_heart_psnr_db|2|+1.2271|—|+1.2271|2|
|fista_expected-fista_dc|anat_myo_psnr_db|2|+1.6757|—|+1.6757|2|
|fista_expected-fista_dc|anat_lv_psnr_db|2|+0.59997|—|+0.59997|2|
|fista_expected-fista_dc|weak_nmse_contrib|2|-6.2833e-05|—|-6.2833e-05|2|
|fista_expected-fista_dc|other_nmse_contrib|2|-0.00014045|—|-0.00014045|2|
|fista_expected-fista_dc|myo_hfen|2|-0.0066199|—|-0.0066199|1|
|fista_expected-fista_dc|myo_nmse_contrib|2|-1.2731e-05|—|-1.2731e-05|2|
|fista_expected-fista_dc|nonmyo_nmse_contrib|2|-0.00019055|—|-0.00019055|2|
|harmonic_dc-prompt|psnr_roi|2|-0.21078|—|-0.21078|1|
|harmonic_dc-prompt|psnr_full|2|+0.36591|—|+0.36591|1|
|harmonic_dc-prompt|ssim_roi|2|-0.010074|—|-0.010074|0|
|harmonic_dc-prompt|xt_ssim|2|-0.017231|—|-0.017231|1|
|harmonic_dc-prompt|hfen_roi|2|-0.059338|—|-0.059338|2|
|harmonic_dc-prompt|anat_heart_psnr_db|2|+0.48538|—|+0.48538|1|
|harmonic_dc-prompt|anat_myo_psnr_db|2|-0.06641|—|-0.06641|1|
|harmonic_dc-prompt|anat_lv_psnr_db|2|+1.2806|—|+1.2806|1|
|harmonic-prompt|psnr_roi|2|-1.3776|—|-1.3776|0|
|harmonic-prompt|psnr_full|2|-1.9181|—|-1.9181|0|
|harmonic-prompt|ssim_roi|2|-0.035685|—|-0.035685|0|
|harmonic-prompt|xt_ssim|2|-0.041444|—|-0.041444|1|
|harmonic-prompt|hfen_roi|2|-0.045895|—|-0.045895|2|
|harmonic-prompt|anat_heart_psnr_db|2|-0.093103|—|-0.093103|1|
|harmonic-prompt|anat_myo_psnr_db|2|-0.62539|—|-0.62539|0|
|harmonic-prompt|anat_lv_psnr_db|2|+0.99265|—|+0.99265|1|
|harmonic-prompt|mean_dice_edes|2|+0.00046283|—|+0.00046283|1|
|harmonic-prompt|lv_dice_edes|2|-0.0072726|—|-0.0072726|0|
|harmonic-prompt|myo_dice_edes|2|+0.0040577|—|+0.0040577|1|
|harmonic-prompt|rv_dice_edes|1|+0.0057019|—|+0.0057019|1|
|harmonic-prompt|lv_myo_hd95_mm|2|-0.017314|—|-0.017314|1|
|harmonic-prompt|lv_hd95_mm|2|+0.17983|—|+0.17983|0|
|harmonic-prompt|myo_hd95_mm|2|-0.21446|—|-0.21446|1|
|harmonic-prompt|rv_hd95_mm|1|+0|—|+0|0|
|harmonic-prompt|abs_lv_fac_err_auto_pp|2|+6.6397|—|+6.6397|0|
|harmonic-prompt|abs_lv_fac_err_oracle_pp|2|+5.8632|—|+5.8632|0|

### check (n=2)

|Сравнение|Метрика|n|Δ|95% ДИ|Медиана Δ|Побед|
|---|---|---:|---:|---|---:|---:|
|harmonic_expected-prompt|psnr_roi|2|+1.1004|—|+1.1004|2|
|harmonic_expected-prompt|psnr_full|2|+5.0841|—|+5.0841|2|
|harmonic_expected-prompt|ssim_roi|2|+0.00086661|—|+0.00086661|1|
|harmonic_expected-prompt|xt_ssim|2|+0.008278|—|+0.008278|1|
|harmonic_expected-prompt|hfen_roi|2|-0.0027251|—|-0.0027251|1|
|harmonic_expected-prompt|anat_heart_psnr_db|2|+0.15132|—|+0.15132|1|
|harmonic_expected-prompt|anat_myo_psnr_db|2|-0.55876|—|-0.55876|0|
|harmonic_expected-prompt|anat_lv_psnr_db|2|+0.71687|—|+0.71687|1|
|fista_expected-prompt|psnr_roi|2|-0.04292|—|-0.04292|1|
|fista_expected-prompt|psnr_full|2|+4.0785|—|+4.0785|2|
|fista_expected-prompt|ssim_roi|2|-0.020325|—|-0.020325|0|
|fista_expected-prompt|xt_ssim|2|+0.0015811|—|+0.0015811|1|
|fista_expected-prompt|hfen_roi|2|+0.01546|—|+0.01546|0|
|fista_expected-prompt|anat_heart_psnr_db|2|-1.0935|—|-1.0935|0|
|fista_expected-prompt|anat_myo_psnr_db|2|-1.3266|—|-1.3266|0|
|fista_expected-prompt|anat_lv_psnr_db|2|-0.27769|—|-0.27769|1|
|harmonic_expected-fista_expected|psnr_roi|2|+1.1433|—|+1.1433|2|
|harmonic_expected-fista_expected|psnr_full|2|+1.0056|—|+1.0056|2|
|harmonic_expected-fista_expected|ssim_roi|2|+0.021192|—|+0.021192|2|
|harmonic_expected-fista_expected|xt_ssim|2|+0.006697|—|+0.006697|1|
|harmonic_expected-fista_expected|hfen_roi|2|-0.018185|—|-0.018185|2|
|harmonic_expected-fista_expected|anat_heart_psnr_db|2|+1.2448|—|+1.2448|2|
|harmonic_expected-fista_expected|anat_myo_psnr_db|2|+0.76783|—|+0.76783|2|
|harmonic_expected-fista_expected|anat_lv_psnr_db|2|+0.99457|—|+0.99457|2|
|harmonic_expected-fista_expected|weak_nmse_contrib|2|-1.0748e-06|—|-1.0748e-06|2|
|harmonic_expected-fista_expected|other_nmse_contrib|2|-0.0003821|—|-0.0003821|2|
|harmonic_expected-fista_expected|myo_hfen|2|-0.0047939|—|-0.0047939|1|
|harmonic_expected-fista_expected|myo_nmse_contrib|2|-1.5359e-05|—|-1.5359e-05|2|
|harmonic_expected-fista_expected|nonmyo_nmse_contrib|2|-0.00036782|—|-0.00036782|2|
|harmonic_dc-fista_dc|psnr_roi|2|+0.85248|—|+0.85248|2|
|harmonic_dc-fista_dc|psnr_full|2|+0.64278|—|+0.64278|2|
|harmonic_dc-fista_dc|ssim_roi|2|+0.021874|—|+0.021874|2|
|harmonic_dc-fista_dc|xt_ssim|2|+0.0074709|—|+0.0074709|1|
|harmonic_dc-fista_dc|hfen_roi|2|-0.021155|—|-0.021155|2|
|harmonic_dc-fista_dc|anat_heart_psnr_db|2|+1.1279|—|+1.1279|2|
|harmonic_dc-fista_dc|anat_myo_psnr_db|2|+0.85097|—|+0.85097|2|
|harmonic_dc-fista_dc|anat_lv_psnr_db|2|+0.83691|—|+0.83691|2|
|harmonic_dc-fista_dc|weak_nmse_contrib|2|+8.2903e-06|—|+8.2903e-06|0|
|harmonic_dc-fista_dc|other_nmse_contrib|2|-0.0003881|—|-0.0003881|2|
|harmonic_dc-fista_dc|myo_hfen|2|-0.011079|—|-0.011079|2|
|harmonic_dc-fista_dc|myo_nmse_contrib|2|-2.3245e-05|—|-2.3245e-05|2|
|harmonic_dc-fista_dc|nonmyo_nmse_contrib|2|-0.00035656|—|-0.00035656|2|
|harmonic-fista|psnr_roi|2|+0.83566|—|+0.83566|2|
|harmonic-fista|psnr_full|2|+0.64615|—|+0.64615|2|
|harmonic-fista|ssim_roi|2|+0.023321|—|+0.023321|2|
|harmonic-fista|xt_ssim|2|+0.0089705|—|+0.0089705|1|
|harmonic-fista|hfen_roi|2|-0.02489|—|-0.02489|2|
|harmonic-fista|anat_heart_psnr_db|2|+1.1624|—|+1.1624|2|
|harmonic-fista|anat_myo_psnr_db|2|+0.91965|—|+0.91965|2|
|harmonic-fista|anat_lv_psnr_db|2|+0.90403|—|+0.90403|2|
|harmonic-fista|weak_nmse_contrib|2|+1.3526e-05|—|+1.3526e-05|0|
|harmonic-fista|other_nmse_contrib|2|-0.00041004|—|-0.00041004|2|
|harmonic-fista|myo_hfen|2|-0.015928|—|-0.015928|2|
|harmonic-fista|myo_nmse_contrib|2|-2.8146e-05|—|-2.8146e-05|2|
|harmonic-fista|nonmyo_nmse_contrib|2|-0.00036837|—|-0.00036837|2|
|harmonic-fista|sense_psnr_roi|2|+1.2113|—|+1.2113|2|
|harmonic-fista|sense_hfen_roi|2|-0.021656|—|-0.021656|2|
|harmonic-fista|sense_xt_ssim|2|+0.011144|—|+0.011144|1|
|harmonic-fista|complex_psnr|2|+1.1663|—|+1.1663|2|
|harmonic-fista|dynamic_complex_psnr|2|+1.0283|—|+1.0283|2|
|harmonic-fista|val_k_res|2|-0.012453|—|-0.012453|2|
|harmonic-fista|train_residual|2|-0.0013476|—|-0.0013476|2|
|harmonic-fista|myo_sense_psnr|2|+0.94525|—|+0.94525|2|
|harmonic-fista|myo_sense_hfen|2|-0.0091092|—|-0.0091092|1|
|harmonic-fista|mean_dice_edes|2|+0.006408|—|+0.006408|1|
|harmonic-fista|lv_dice_edes|2|+0.0023448|—|+0.0023448|1|
|harmonic-fista|myo_dice_edes|2|+0.0031077|—|+0.0031077|1|
|harmonic-fista|rv_dice_edes|2|+0.013772|—|+0.013772|2|
|harmonic-fista|lv_myo_hd95_mm|2|+0|—|+0|0|
|harmonic-fista|lv_hd95_mm|2|+0|—|+0|0|
|harmonic-fista|myo_hd95_mm|2|+0|—|+0|0|
|harmonic-fista|rv_hd95_mm|2|-1.1777|—|-1.1777|1|
|harmonic-fista|abs_lv_fac_err_auto_pp|2|-0.31245|—|-0.31245|1|
|harmonic-fista|abs_lv_fac_err_oracle_pp|2|-0.026515|—|-0.026515|1|
|fista-prompt|psnr_roi|2|-2.4295|—|-2.4295|1|
|fista-prompt|psnr_full|2|-1.6361|—|-1.6361|1|
|fista-prompt|ssim_roi|2|-0.060359|—|-0.060359|0|
|fista-prompt|xt_ssim|2|-0.039221|—|-0.039221|1|
|fista-prompt|hfen_roi|2|+0.035537|—|+0.035537|0|
|fista-prompt|anat_heart_psnr_db|2|-2.1704|—|-2.1704|0|
|fista-prompt|anat_myo_psnr_db|2|-3.2357|—|-3.2357|0|
|fista-prompt|anat_lv_psnr_db|2|-1.1481|—|-1.1481|1|
|fista-prompt|mean_dice_edes|2|-0.054315|—|-0.054315|0|
|fista-prompt|lv_dice_edes|2|-0.017286|—|-0.017286|0|
|fista-prompt|myo_dice_edes|2|-0.028288|—|-0.028288|0|
|fista-prompt|rv_dice_edes|2|-0.11737|—|-0.11737|0|
|fista-prompt|lv_myo_hd95_mm|2|+0.04136|—|+0.04136|0|
|fista-prompt|lv_hd95_mm|2|+0|—|+0|0|
|fista-prompt|myo_hd95_mm|2|+0.08272|—|+0.08272|0|
|fista-prompt|rv_hd95_mm|2|+4.574|—|+4.574|0|
|fista-prompt|abs_lv_fac_err_auto_pp|2|+2.8397|—|+2.8397|0|
|fista-prompt|abs_lv_fac_err_oracle_pp|2|+2.8928|—|+2.8928|0|
|fista_dc-fista|psnr_roi|2|+0.662|—|+0.662|2|
|fista_dc-fista|psnr_full|2|+1.694|—|+1.694|2|
|fista_dc-fista|ssim_roi|2|+0.019476|—|+0.019476|2|
|fista_dc-fista|xt_ssim|2|+0.020891|—|+0.020891|2|
|fista_dc-fista|hfen_roi|2|-0.011935|—|-0.011935|2|
|fista_dc-fista|anat_heart_psnr_db|2|+0.31926|—|+0.31926|2|
|fista_dc-fista|anat_myo_psnr_db|2|+0.48656|—|+0.48656|2|
|fista_dc-fista|anat_lv_psnr_db|2|+0.25388|—|+0.25388|2|
|fista_dc-fista|weak_nmse_contrib|2|-9.9459e-05|—|-9.9459e-05|2|
|fista_dc-fista|other_nmse_contrib|2|-0.00018563|—|-0.00018563|2|
|fista_dc-fista|myo_hfen|2|-0.010227|—|-0.010227|2|
|fista_dc-fista|myo_nmse_contrib|2|-1.7909e-05|—|-1.7909e-05|2|
|fista_dc-fista|nonmyo_nmse_contrib|2|-0.00026718|—|-0.00026718|2|
|fista_expected-fista_dc|psnr_roi|2|+1.7246|—|+1.7246|2|
|fista_expected-fista_dc|psnr_full|2|+4.0206|—|+4.0206|2|
|fista_expected-fista_dc|ssim_roi|2|+0.020558|—|+0.020558|2|
|fista_expected-fista_dc|xt_ssim|2|+0.019912|—|+0.019912|2|
|fista_expected-fista_dc|hfen_roi|2|-0.0081428|—|-0.0081428|2|
|fista_expected-fista_dc|anat_heart_psnr_db|2|+0.75765|—|+0.75765|2|
|fista_expected-fista_dc|anat_myo_psnr_db|2|+1.4226|—|+1.4226|1|
|fista_expected-fista_dc|anat_lv_psnr_db|2|+0.61653|—|+0.61653|2|
|fista_expected-fista_dc|weak_nmse_contrib|2|-0.0001233|—|-0.0001233|2|
|fista_expected-fista_dc|other_nmse_contrib|2|-0.00033948|—|-0.00033948|2|
|fista_expected-fista_dc|myo_hfen|2|-0.012894|—|-0.012894|2|
|fista_expected-fista_dc|myo_nmse_contrib|2|-3.6854e-05|—|-3.6854e-05|1|
|fista_expected-fista_dc|nonmyo_nmse_contrib|2|-0.00042593|—|-0.00042593|2|
|harmonic_dc-prompt|psnr_roi|2|-0.91501|—|-0.91501|1|
|harmonic_dc-prompt|psnr_full|2|+0.70065|—|+0.70065|1|
|harmonic_dc-prompt|ssim_roi|2|-0.019009|—|-0.019009|1|
|harmonic_dc-prompt|xt_ssim|2|-0.01086|—|-0.01086|1|
|harmonic_dc-prompt|hfen_roi|2|+0.0024475|—|+0.0024475|1|
|harmonic_dc-prompt|anat_heart_psnr_db|2|-0.72325|—|-0.72325|1|
|harmonic_dc-prompt|anat_myo_psnr_db|2|-1.8982|—|-1.8982|0|
|harmonic_dc-prompt|anat_lv_psnr_db|2|-0.057317|—|-0.057317|1|
|harmonic-prompt|psnr_roi|2|-1.5938|—|-1.5938|1|
|harmonic-prompt|psnr_full|2|-0.98998|—|-0.98998|1|
|harmonic-prompt|ssim_roi|2|-0.037039|—|-0.037039|1|
|harmonic-prompt|xt_ssim|2|-0.030251|—|-0.030251|1|
|harmonic-prompt|hfen_roi|2|+0.010647|—|+0.010647|1|
|harmonic-prompt|anat_heart_psnr_db|2|-1.008|—|-1.008|1|
|harmonic-prompt|anat_myo_psnr_db|2|-2.3161|—|-2.3161|0|
|harmonic-prompt|anat_lv_psnr_db|2|-0.24408|—|-0.24408|1|
|harmonic-prompt|mean_dice_edes|2|-0.047907|—|-0.047907|0|
|harmonic-prompt|lv_dice_edes|2|-0.014941|—|-0.014941|0|
|harmonic-prompt|myo_dice_edes|2|-0.025181|—|-0.025181|0|
|harmonic-prompt|rv_dice_edes|2|-0.1036|—|-0.1036|0|
|harmonic-prompt|lv_myo_hd95_mm|2|+0.04136|—|+0.04136|0|
|harmonic-prompt|lv_hd95_mm|2|+0|—|+0|0|
|harmonic-prompt|myo_hd95_mm|2|+0.08272|—|+0.08272|0|
|harmonic-prompt|rv_hd95_mm|2|+3.3963|—|+3.3963|0|
|harmonic-prompt|abs_lv_fac_err_auto_pp|2|+2.5273|—|+2.5273|0|
|harmonic-prompt|abs_lv_fac_err_oracle_pp|2|+2.8663|—|+2.8663|0|

### 0.55T (n=14)

|Сравнение|Метрика|n|Δ|95% ДИ|Медиана Δ|Побед|
|---|---|---:|---:|---|---:|---:|
|harmonic_expected-prompt|psnr_roi|14|+1.1766|[0.53833, 1.8963]|+0.69057|12|
|harmonic_expected-prompt|psnr_full|14|+5.8279|[5.3967, 6.2489]|+5.65|14|
|harmonic_expected-prompt|ssim_roi|14|+0.0015347|[-0.0037688, 0.0065371]|+0.0012568|7|
|harmonic_expected-prompt|xt_ssim|14|+0.0015562|[-0.006876, 0.011984]|-0.0048535|4|
|harmonic_expected-prompt|hfen_roi|14|-0.0074803|[-0.013106, -0.0017471]|-0.00752|10|
|harmonic_expected-prompt|anat_heart_psnr_db|14|+0.17582|[-0.2883, 0.71641]|-0.034448|7|
|harmonic_expected-prompt|anat_myo_psnr_db|14|-0.1776|[-0.7771, 0.50195]|-0.4934|6|
|harmonic_expected-prompt|anat_lv_psnr_db|14|+0.2844|[-0.11065, 0.76505]|-0.021585|7|
|fista_expected-prompt|psnr_roi|14|-0.15025|[-0.62793, 0.37455]|-0.26182|5|
|fista_expected-prompt|psnr_full|14|+4.7602|[4.4446, 5.07]|+4.7681|14|
|fista_expected-prompt|ssim_roi|14|-0.014529|[-0.019846, -0.0093139]|-0.015216|1|
|fista_expected-prompt|xt_ssim|14|-0.030116|[-0.042601, -0.017456]|-0.028683|2|
|fista_expected-prompt|hfen_roi|14|+0.0098417|[0.0013373, 0.018666]|+0.0070959|3|
|fista_expected-prompt|anat_heart_psnr_db|14|-0.94992|[-1.4512, -0.39222]|-0.95697|2|
|fista_expected-prompt|anat_myo_psnr_db|14|-1.2741|[-1.876, -0.59787]|-1.5747|2|
|fista_expected-prompt|anat_lv_psnr_db|14|-0.9193|[-1.4443, -0.38269]|-1.005|3|
|harmonic_expected-fista_expected|psnr_roi|14|+1.3268|[0.94342, 1.7546]|+0.93664|14|
|harmonic_expected-fista_expected|psnr_full|14|+1.0677|[0.7354, 1.4546]|+0.73384|14|
|harmonic_expected-fista_expected|ssim_roi|14|+0.016063|[0.013404, 0.018882]|+0.016393|14|
|harmonic_expected-fista_expected|xt_ssim|14|+0.031672|[0.024619, 0.039074]|+0.028179|14|
|harmonic_expected-fista_expected|hfen_roi|14|-0.017322|[-0.026271, -0.0089144]|-0.0086354|12|
|harmonic_expected-fista_expected|anat_heart_psnr_db|14|+1.1257|[0.88472, 1.4221]|+0.9603|14|
|harmonic_expected-fista_expected|anat_myo_psnr_db|14|+1.0965|[0.85288, 1.3995]|+1.025|14|
|harmonic_expected-fista_expected|anat_lv_psnr_db|14|+1.2037|[1.0155, 1.476]|+1.0828|14|
|harmonic_expected-fista_expected|weak_nmse_contrib|14|-1.0293e-06|[-1.4145e-06, -6.5966e-07]|-9.7967e-07|13|
|harmonic_expected-fista_expected|other_nmse_contrib|14|-0.00013845|[-0.00017344, -0.00010682]|-0.000114|14|
|harmonic_expected-fista_expected|myo_hfen|14|-0.0057813|[-0.016248, 0.0026468]|-0.003003|9|
|harmonic_expected-fista_expected|myo_nmse_contrib|14|-9.977e-06|[-1.333e-05, -6.9689e-06]|-9.2161e-06|14|
|harmonic_expected-fista_expected|nonmyo_nmse_contrib|14|-0.00012951|[-0.00016268, -9.9463e-05]|-0.00010345|14|
|harmonic_dc-fista_dc|psnr_roi|14|+0.73376|[0.44473, 1.0712]|+0.42731|14|
|harmonic_dc-fista_dc|psnr_full|14|+0.20529|[0.11549, 0.31094]|+0.10858|14|
|harmonic_dc-fista_dc|ssim_roi|14|+0.018156|[0.015085, 0.021452]|+0.018307|14|
|harmonic_dc-fista_dc|xt_ssim|14|+0.034582|[0.026435, 0.043388]|+0.032223|14|
|harmonic_dc-fista_dc|hfen_roi|14|-0.021102|[-0.030095, -0.012729]|-0.013904|14|
|harmonic_dc-fista_dc|anat_heart_psnr_db|14|+0.82157|[0.67652, 0.98416]|+0.71486|14|
|harmonic_dc-fista_dc|anat_myo_psnr_db|14|+0.87702|[0.75302, 0.98889]|+0.91476|14|
|harmonic_dc-fista_dc|anat_lv_psnr_db|14|+0.92525|[0.78735, 1.1169]|+0.81684|14|
|harmonic_dc-fista_dc|weak_nmse_contrib|14|+1.114e-05|[7.078e-06, 1.5105e-05]|+1.2131e-05|1|
|harmonic_dc-fista_dc|other_nmse_contrib|14|-0.00013569|[-0.00017167, -0.00010401]|-0.00011129|14|
|harmonic_dc-fista_dc|myo_hfen|14|-0.015543|[-0.02822, -0.0057535]|-0.0090753|11|
|harmonic_dc-fista_dc|myo_nmse_contrib|14|-1.5805e-05|[-2.0172e-05, -1.1487e-05]|-1.8376e-05|14|
|harmonic_dc-fista_dc|nonmyo_nmse_contrib|14|-0.00010874|[-0.000144, -7.7264e-05]|-9.1326e-05|14|
|harmonic-fista|psnr_roi|14|+0.62562|[0.35166, 0.94473]|+0.32132|14|
|harmonic-fista|psnr_full|14|+0.28778|[0.23859, 0.34067]|+0.26859|14|
|harmonic-fista|ssim_roi|14|+0.018936|[0.01513, 0.022834]|+0.02047|14|
|harmonic-fista|xt_ssim|14|+0.036531|[0.026732, 0.047208]|+0.035448|14|
|harmonic-fista|hfen_roi|14|-0.024345|[-0.033251, -0.015879]|-0.018909|14|
|harmonic-fista|anat_heart_psnr_db|14|+0.84393|[0.7086, 0.99691]|+0.73806|14|
|harmonic-fista|anat_myo_psnr_db|14|+0.94361|[0.82159, 1.0497]|+0.9663|14|
|harmonic-fista|anat_lv_psnr_db|14|+0.9637|[0.82782, 1.1554]|+0.84996|14|
|harmonic-fista|weak_nmse_contrib|14|+2.5887e-05|[1.5645e-05, 3.5963e-05]|+2.6552e-05|2|
|harmonic-fista|other_nmse_contrib|14|-0.0001502|[-0.00018704, -0.00011806]|-0.0001274|14|
|harmonic-fista|myo_hfen|14|-0.022499|[-0.037112, -0.011453]|-0.015364|13|
|harmonic-fista|myo_nmse_contrib|14|-2.0505e-05|[-2.5764e-05, -1.5074e-05]|-2.3986e-05|14|
|harmonic-fista|nonmyo_nmse_contrib|14|-0.00010381|[-0.00014058, -6.9133e-05]|-9.6968e-05|14|
|harmonic-fista|sense_psnr_roi|14|+1.4185|[1.031, 1.8514]|+1.0485|14|
|harmonic-fista|sense_hfen_roi|14|-0.021485|[-0.030461, -0.013034]|-0.013407|14|
|harmonic-fista|sense_xt_ssim|14|+0.039737|[0.030804, 0.049003]|+0.039109|14|
|harmonic-fista|complex_psnr|14|+1.5579|[1.212, 1.9328]|+1.1861|14|
|harmonic-fista|dynamic_complex_psnr|14|+1.2365|[0.89746, 1.6015]|+0.86777|14|
|harmonic-fista|val_k_res|14|-0.030605|[-0.055642, -0.0089584]|-0.0076329|14|
|harmonic-fista|train_residual|14|-0.00096747|[-0.0011959, -0.00072393]|-0.0010164|14|
|harmonic-fista|myo_sense_psnr|14|+1.3987|[1.1284, 1.7534]|+1.2519|14|
|harmonic-fista|myo_sense_hfen|14|-0.012887|[-0.025719, -0.0027356]|-0.0080915|10|
|harmonic-fista|mean_dice_edes|14|-0.0079283|[-0.019176, 0.00086593]|-0.0013911|4|
|harmonic-fista|lv_dice_edes|14|-0.013612|[-0.02812, -0.0028546]|-0.0045098|3|
|harmonic-fista|myo_dice_edes|14|-0.0033845|[-0.015472, 0.0090796]|-0.0033785|5|
|harmonic-fista|rv_dice_edes|9|-0.0016086|[-0.0051284, 0.0019796]|-0.0021022|3|
|harmonic-fista|lv_myo_hd95_mm|14|+1.3066|[-0.052438, 3.2382]|+0.04136|4|
|harmonic-fista|lv_hd95_mm|14|+1.2621|[-0.0065906, 3.0893]|+0|3|
|harmonic-fista|myo_hd95_mm|14|+1.3511|[-0.14364, 3.504]|+0|5|
|harmonic-fista|rv_hd95_mm|9|+0.086879|[-0.019301, 0.2342]|+0|2|
|harmonic-fista|abs_lv_fac_err_auto_pp|14|+2.5314|[-2.6702, 7.4156]|+2.1933|2|
|harmonic-fista|abs_lv_fac_err_oracle_pp|14|+7.4931|[2.2381, 14.415]|+2.5731|1|
|fista-prompt|psnr_roi|14|-3.4701|[-4.3532, -2.4709]|-4.0612|1|
|fista-prompt|psnr_full|14|-4.666|[-5.0969, -4.1438]|-5.0613|0|
|fista-prompt|ssim_roi|14|-0.06199|[-0.074632, -0.048509]|-0.070958|0|
|fista-prompt|xt_ssim|14|-0.08003|[-0.097073, -0.06073]|-0.088525|0|
|fista-prompt|hfen_roi|14|+0.035598|[0.02562, 0.045876]|+0.032705|0|
|fista-prompt|anat_heart_psnr_db|14|-2.8026|[-3.496, -2.0474]|-3.1127|1|
|fista-prompt|anat_myo_psnr_db|14|-4.9073|[-5.8603, -3.8446]|-5.5127|0|
|fista-prompt|anat_lv_psnr_db|14|-2.0505|[-2.6571, -1.3987]|-2.3315|1|
|fista-prompt|mean_dice_edes|14|+0.0063622|[-0.012031, 0.028774]|-0.0081772|3|
|fista-prompt|lv_dice_edes|14|+0.0057847|[-0.0086883, 0.024887]|-0.0065891|5|
|fista-prompt|myo_dice_edes|14|+0.0076854|[-0.017273, 0.036717]|-0.01404|3|
|fista-prompt|rv_dice_edes|9|-0.006167|[-0.022025, 0.0053281]|-0.0041007|4|
|fista-prompt|lv_myo_hd95_mm|14|-1.4104|[-3.474, 0.016982]|+0.0034309|6|
|fista-prompt|lv_hd95_mm|14|-1.1594|[-2.8963, 0.077215]|+0|5|
|fista-prompt|myo_hd95_mm|14|-1.6613|[-3.9798, -0.018844]|+0|6|
|fista-prompt|rv_hd95_mm|9|-0.21215|[-0.60348, 0.11499]|+0|4|
|fista-prompt|abs_lv_fac_err_auto_pp|14|-0.65239|[-6.2281, 5.265]|-0.34568|8|
|fista-prompt|abs_lv_fac_err_oracle_pp|14|-5.0334|[-12.525, 0.66654]|-0.048653|8|
|fista_dc-fista|psnr_roi|14|+0.94371|[0.77774, 1.1025]|+0.96191|14|
|fista_dc-fista|psnr_full|14|+2.5894|[2.5001, 2.6767]|+2.6143|14|
|fista_dc-fista|ssim_roi|14|+0.022173|[0.016584, 0.027581]|+0.02285|14|
|fista_dc-fista|xt_ssim|14|+0.022456|[0.015332, 0.029634]|+0.020362|14|
|fista_dc-fista|hfen_roi|14|-0.013507|[-0.01706, -0.0099115]|-0.013415|14|
|fista_dc-fista|anat_heart_psnr_db|14|+0.52044|[0.43463, 0.60318]|+0.52489|14|
|fista_dc-fista|anat_myo_psnr_db|14|+0.83327|[0.71065, 0.95701]|+0.87501|14|
|fista_dc-fista|anat_lv_psnr_db|14|+0.31949|[0.24829, 0.39246]|+0.29204|14|
|fista_dc-fista|weak_nmse_contrib|14|-0.00011404|[-0.00015631, -7.2207e-05]|-0.00011745|14|
|fista_dc-fista|other_nmse_contrib|14|-0.00017526|[-0.00021864, -0.00013032]|-0.00019602|14|
|fista_dc-fista|myo_hfen|14|-0.015207|[-0.019301, -0.011324]|-0.013341|14|
|fista_dc-fista|myo_nmse_contrib|14|-1.9724e-05|[-2.5247e-05, -1.4048e-05]|-2.1e-05|14|
|fista_dc-fista|nonmyo_nmse_contrib|14|-0.00026958|[-0.0003431, -0.00019122]|-0.00029658|14|
|fista_expected-fista_dc|psnr_roi|14|+2.3761|[1.872, 2.8666]|+2.3749|14|
|fista_expected-fista_dc|psnr_full|14|+6.8367|[6.2646, 7.3608]|+7.4063|14|
|fista_expected-fista_dc|ssim_roi|14|+0.025289|[0.020199, 0.030198]|+0.027232|14|
|fista_expected-fista_dc|xt_ssim|14|+0.027457|[0.020934, 0.03353]|+0.027863|14|
|fista_expected-fista_dc|hfen_roi|14|-0.012249|[-0.014012, -0.010387]|-0.013109|14|
|fista_expected-fista_dc|anat_heart_psnr_db|14|+1.3323|[1.0913, 1.5683]|+1.3253|14|
|fista_expected-fista_dc|anat_myo_psnr_db|14|+2.7999|[2.2338, 3.3683]|+2.9211|14|
|fista_expected-fista_dc|anat_lv_psnr_db|14|+0.81173|[0.64367, 0.98368]|+0.72838|14|
|fista_expected-fista_dc|weak_nmse_contrib|14|-0.00013465|[-0.00018372, -8.5138e-05]|-0.00013665|14|
|fista_expected-fista_dc|other_nmse_contrib|14|-0.00034141|[-0.00042307, -0.00025392]|-0.00038001|14|
|fista_expected-fista_dc|myo_hfen|14|-0.023738|[-0.03247, -0.016729]|-0.017549|14|
|fista_expected-fista_dc|myo_nmse_contrib|14|-4.186e-05|[-5.2961e-05, -3.0071e-05]|-4.3123e-05|14|
|fista_expected-fista_dc|nonmyo_nmse_contrib|14|-0.0004342|[-0.00054698, -0.00031281]|-0.00048832|14|
|harmonic_dc-prompt|psnr_roi|14|-1.7926|[-2.7581, -0.67088]|-2.6501|3|
|harmonic_dc-prompt|psnr_full|14|-1.8712|[-2.3336, -1.3115]|-2.2061|1|
|harmonic_dc-prompt|ssim_roi|14|-0.021661|[-0.030037, -0.012852]|-0.027345|3|
|harmonic_dc-prompt|xt_ssim|14|-0.022991|[-0.035818, -0.0079179]|-0.032977|3|
|harmonic_dc-prompt|hfen_roi|14|+0.00098909|[-0.0054177, 0.0069864]|+0.003387|6|
|harmonic_dc-prompt|anat_heart_psnr_db|14|-1.4606|[-2.0561, -0.76192]|-1.9589|3|
|harmonic_dc-prompt|anat_myo_psnr_db|14|-3.197|[-4.1051, -2.1672]|-3.8459|1|
|harmonic_dc-prompt|anat_lv_psnr_db|14|-0.80578|[-1.3045, -0.21651]|-1.0707|3|
|harmonic-prompt|psnr_roi|14|-2.8445|[-3.9292, -1.5781]|-3.889|3|
|harmonic-prompt|psnr_full|14|-4.3782|[-4.8412, -3.8164]|-4.8365|0|
|harmonic-prompt|ssim_roi|14|-0.043055|[-0.056394, -0.028598]|-0.054683|0|
|harmonic-prompt|xt_ssim|14|-0.043498|[-0.063254, -0.021297]|-0.054117|3|
|harmonic-prompt|hfen_roi|14|+0.011253|[0.0023671, 0.019141]|+0.018316|3|
|harmonic-prompt|anat_heart_psnr_db|14|-1.9587|[-2.6238, -1.1911]|-2.4155|2|
|harmonic-prompt|anat_myo_psnr_db|14|-3.9637|[-4.986, -2.8259]|-4.6457|0|
|harmonic-prompt|anat_lv_psnr_db|14|-1.0868|[-1.6247, -0.45569]|-1.4747|3|
|harmonic-prompt|mean_dice_edes|14|-0.0015661|[-0.013029, 0.011122]|-0.0071516|3|
|harmonic-prompt|lv_dice_edes|14|-0.0078268|[-0.014103, -0.0012791]|-0.012092|4|
|harmonic-prompt|myo_dice_edes|14|+0.0043009|[-0.01664, 0.026509]|-0.0062063|6|
|harmonic-prompt|rv_dice_edes|9|-0.0077756|[-0.026376, 0.0053862]|-0.0038198|3|
|harmonic-prompt|lv_myo_hd95_mm|14|-0.10377|[-0.26692, 0.044792]|+0|6|
|harmonic-prompt|lv_hd95_mm|14|+0.10268|[-0.039171, 0.27439]|+0|3|
|harmonic-prompt|myo_hd95_mm|14|-0.31022|[-0.59504, -0.036958]|-0.08272|7|
|harmonic-prompt|rv_hd95_mm|9|-0.12527|[-0.57053, 0.27919]|+0|4|
|harmonic-prompt|abs_lv_fac_err_auto_pp|14|+1.879|[0.57392, 3.0508]|+1.9648|2|
|harmonic-prompt|abs_lv_fac_err_oracle_pp|14|+2.4596|[0.74381, 4.2707]|+2.8035|3|

### 1.5T (n=11)

|Сравнение|Метрика|n|Δ|95% ДИ|Медиана Δ|Побед|
|---|---|---:|---:|---|---:|---:|
|harmonic_expected-prompt|psnr_roi|11|+3.4338|[2.2279, 4.8644]|+3.5134|11|
|harmonic_expected-prompt|psnr_full|11|+8.852|[8.0881, 9.5516]|+9.268|11|
|harmonic_expected-prompt|ssim_roi|11|+0.019536|[0.011871, 0.027259]|+0.018536|9|
|harmonic_expected-prompt|xt_ssim|11|+0.016422|[-0.00277, 0.037291]|+0.019594|9|
|harmonic_expected-prompt|hfen_roi|11|-0.058486|[-0.097096, -0.024579]|-0.030089|9|
|harmonic_expected-prompt|anat_heart_psnr_db|11|+1.4165|[0.46284, 2.3676]|+1.4209|8|
|harmonic_expected-prompt|anat_myo_psnr_db|11|+1.7769|[0.55883, 2.9109]|+2.6397|8|
|harmonic_expected-prompt|anat_lv_psnr_db|11|+1.4265|[0.20825, 2.728]|+0.7506|9|
|fista_expected-prompt|psnr_roi|11|+2.7026|[1.486, 4.0664]|+3.0403|9|
|fista_expected-prompt|psnr_full|11|+8.064|[7.3332, 8.7942]|+8.216|11|
|fista_expected-prompt|ssim_roi|11|+0.012122|[0.0032352, 0.020033]|+0.014399|9|
|fista_expected-prompt|xt_ssim|11|+0.0068587|[-0.013174, 0.027579]|+0.0099712|8|
|fista_expected-prompt|hfen_roi|11|-0.050841|[-0.088314, -0.016742]|-0.023295|8|
|fista_expected-prompt|anat_heart_psnr_db|11|+0.69412|[-0.25924, 1.6439]|+0.71961|8|
|fista_expected-prompt|anat_myo_psnr_db|11|+1.0901|[-0.21295, 2.2863]|+2.0455|8|
|fista_expected-prompt|anat_lv_psnr_db|11|+0.75713|[-0.36271, 1.9226]|+0.18849|6|
|harmonic_expected-fista_expected|psnr_roi|11|+0.73117|[0.51851, 0.99123]|+0.57431|11|
|harmonic_expected-fista_expected|psnr_full|11|+0.78802|[0.52207, 1.0905]|+0.49368|11|
|harmonic_expected-fista_expected|ssim_roi|11|+0.0074134|[0.0052084, 0.010068]|+0.0060253|11|
|harmonic_expected-fista_expected|xt_ssim|11|+0.0095631|[0.0065524, 0.01255]|+0.0097764|11|
|harmonic_expected-fista_expected|hfen_roi|11|-0.0076447|[-0.013642, -0.0022166]|-0.004873|8|
|harmonic_expected-fista_expected|anat_heart_psnr_db|11|+0.72239|[0.53982, 0.95098]|+0.65414|11|
|harmonic_expected-fista_expected|anat_myo_psnr_db|11|+0.6868|[0.54403, 0.82538]|+0.66681|11|
|harmonic_expected-fista_expected|anat_lv_psnr_db|11|+0.66936|[0.48445, 0.88827]|+0.58731|11|
|harmonic_expected-fista_expected|weak_nmse_contrib|11|-3.2053e-07|[-4.9933e-07, -1.6819e-07]|-2.8481e-07|11|
|harmonic_expected-fista_expected|other_nmse_contrib|11|-5.6267e-05|[-8.7665e-05, -3.056e-05]|-3.2901e-05|11|
|harmonic_expected-fista_expected|myo_hfen|11|-0.00040125|[-0.0054262, 0.0037359]|+3.8329e-05|5|
|harmonic_expected-fista_expected|myo_nmse_contrib|11|-4.5609e-06|[-7.4577e-06, -2.3746e-06]|-2.4521e-06|11|
|harmonic_expected-fista_expected|nonmyo_nmse_contrib|11|-5.2027e-05|[-8.2382e-05, -2.7711e-05]|-3.0378e-05|11|
|harmonic_dc-fista_dc|psnr_roi|11|+0.26257|[0.14056, 0.42207]|+0.19313|10|
|harmonic_dc-fista_dc|psnr_full|11|+0.08241|[0.047002, 0.12061]|+0.068903|11|
|harmonic_dc-fista_dc|ssim_roi|11|+0.0074241|[0.0054691, 0.0097998]|+0.00622|11|
|harmonic_dc-fista_dc|xt_ssim|11|+0.0091878|[0.0062597, 0.01207]|+0.0086119|11|
|harmonic_dc-fista_dc|hfen_roi|11|-0.0078281|[-0.013204, -0.002871]|-0.0051878|8|
|harmonic_dc-fista_dc|anat_heart_psnr_db|11|+0.54178|[0.37816, 0.74865]|+0.47213|11|
|harmonic_dc-fista_dc|anat_myo_psnr_db|11|+0.5989|[0.43708, 0.77299]|+0.59516|11|
|harmonic_dc-fista_dc|anat_lv_psnr_db|11|+0.56347|[0.40242, 0.74665]|+0.49059|11|
|harmonic_dc-fista_dc|weak_nmse_contrib|11|+3.788e-06|[2.057e-06, 5.5634e-06]|+4.1007e-06|0|
|harmonic_dc-fista_dc|other_nmse_contrib|11|-4.9955e-05|[-8.2639e-05, -2.3339e-05]|-2.7503e-05|11|
|harmonic_dc-fista_dc|myo_hfen|11|-0.0039606|[-0.009043, 0.00014684]|-0.0031666|8|
|harmonic_dc-fista_dc|myo_nmse_contrib|11|-6.3404e-06|[-9.5576e-06, -3.8595e-06]|-5.4127e-06|11|
|harmonic_dc-fista_dc|nonmyo_nmse_contrib|11|-3.9827e-05|[-7.1344e-05, -1.516e-05]|-1.9814e-05|10|
|harmonic-fista|psnr_roi|11|+0.18592|[0.092325, 0.30787]|+0.1371|10|
|harmonic-fista|psnr_full|11|+0.18997|[0.15928, 0.22323]|+0.17029|11|
|harmonic-fista|ssim_roi|11|+0.0069348|[0.0049139, 0.0091383]|+0.007047|11|
|harmonic-fista|xt_ssim|11|+0.008018|[0.0045518, 0.011616]|+0.0084131|10|
|harmonic-fista|hfen_roi|11|-0.0089684|[-0.013971, -0.0042514]|-0.0069227|10|
|harmonic-fista|anat_heart_psnr_db|11|+0.53202|[0.37952, 0.7214]|+0.45229|11|
|harmonic-fista|anat_myo_psnr_db|11|+0.61908|[0.45397, 0.80088]|+0.61206|11|
|harmonic-fista|anat_lv_psnr_db|11|+0.60987|[0.44484, 0.78997]|+0.63429|11|
|harmonic-fista|weak_nmse_contrib|11|+9.1915e-06|[4.8283e-06, 1.3699e-05]|+1.1596e-05|0|
|harmonic-fista|other_nmse_contrib|11|-5.2333e-05|[-8.5126e-05, -2.5415e-05]|-3.0962e-05|11|
|harmonic-fista|myo_hfen|11|-0.0076589|[-0.01281, -0.0033777]|-0.0055113|9|
|harmonic-fista|myo_nmse_contrib|11|-7.5778e-06|[-1.1152e-05, -4.8009e-06]|-6.0921e-06|11|
|harmonic-fista|nonmyo_nmse_contrib|11|-3.5563e-05|[-6.7292e-05, -1.1083e-05]|-1.8004e-05|10|
|harmonic-fista|sense_psnr_roi|11|+0.78603|[0.58798, 1.0217]|+0.62016|11|
|harmonic-fista|sense_hfen_roi|11|-0.010359|[-0.016055, -0.0050415]|-0.0071521|9|
|harmonic-fista|sense_xt_ssim|11|+0.011301|[0.007313, 0.015352]|+0.011212|11|
|harmonic-fista|complex_psnr|11|+0.93616|[0.78558, 1.1036]|+0.8188|11|
|harmonic-fista|dynamic_complex_psnr|11|+0.7978|[0.64292, 0.98678]|+0.67868|11|
|harmonic-fista|val_k_res|11|-0.024506|[-0.036929, -0.011994]|-0.021726|9|
|harmonic-fista|train_residual|11|-0.00071237|[-0.00084892, -0.00057049]|-0.00069977|11|
|harmonic-fista|myo_sense_psnr|11|+0.86408|[0.71708, 0.99774]|+0.86622|11|
|harmonic-fista|myo_sense_hfen|11|-0.0051085|[-0.010461, -0.00037334]|-0.0015347|8|
|harmonic-fista|mean_dice_edes|11|-0.00059236|[-0.0038511, 0.0032405]|-0.0015242|5|
|harmonic-fista|lv_dice_edes|11|-0.00041327|[-0.0031949, 0.0025136]|+0.0008719|6|
|harmonic-fista|myo_dice_edes|11|-2.9331e-06|[-0.0062395, 0.0074461]|-0.00038799|5|
|harmonic-fista|rv_dice_edes|11|-0.0013609|[-0.0039145, 0.0012993]|-0.0034199|4|
|harmonic-fista|lv_myo_hd95_mm|11|+0|[0, 0]|+0|0|
|harmonic-fista|lv_hd95_mm|11|+0|[0, 0]|+0|0|
|harmonic-fista|myo_hd95_mm|11|+0|[0, 0]|+0|0|
|harmonic-fista|rv_hd95_mm|11|-0.020812|[-0.11649, 0.040981]|+0|1|
|harmonic-fista|abs_lv_fac_err_auto_pp|11|-0.10927|[-0.81486, 0.60825]|+0.10315|5|
|harmonic-fista|abs_lv_fac_err_oracle_pp|11|+0.49336|[-0.37351, 1.4237]|+0.34208|4|
|fista-prompt|psnr_roi|11|-2.1087|[-3.2277, -0.76502]|-2.2808|1|
|fista-prompt|psnr_full|11|-2.5955|[-3.0527, -2.0829]|-2.7467|0|
|fista-prompt|ssim_roi|11|-0.060294|[-0.079123, -0.042268]|-0.064377|0|
|fista-prompt|xt_ssim|11|-0.056817|[-0.086569, -0.029324]|-0.052924|1|
|fista-prompt|hfen_roi|11|-0.021241|[-0.056679, 0.010651]|+0.013374|5|
|fista-prompt|anat_heart_psnr_db|11|-1.4044|[-2.0857, -0.62369]|-1.7295|2|
|fista-prompt|anat_myo_psnr_db|11|-2.2859|[-2.7644, -1.7761]|-2.5334|0|
|fista-prompt|anat_lv_psnr_db|11|-0.26112|[-1.2583, 0.80547]|-0.86919|4|
|fista-prompt|mean_dice_edes|11|+0.0012212|[-0.0090247, 0.010494]|+0.0029088|6|
|fista-prompt|lv_dice_edes|11|-0.0041564|[-0.0099435, 0.00037349]|-0.0031123|4|
|fista-prompt|myo_dice_edes|11|+0.00051427|[-0.01934, 0.01951]|+0.0015917|6|
|fista-prompt|rv_dice_edes|11|+0.0073058|[-0.0010236, 0.016748]|+0.0030526|7|
|fista-prompt|lv_myo_hd95_mm|11|-0.084397|[-0.19913, 0]|+0|3|
|fista-prompt|lv_hd95_mm|11|-0.065279|[-0.19869, 0.0028497]|+0|1|
|fista-prompt|myo_hd95_mm|11|-0.10351|[-0.22603, 0]|+0|3|
|fista-prompt|rv_hd95_mm|11|-0.2374|[-0.52906, -0.019948]|+0|4|
|fista-prompt|abs_lv_fac_err_auto_pp|11|+1.5994|[0.44163, 2.7015]|+2.1987|2|
|fista-prompt|abs_lv_fac_err_oracle_pp|11|+1.8079|[0.57296, 2.9689]|+2.1107|2|
|fista_dc-fista|psnr_roi|11|+1.3185|[1.2273, 1.4122]|+1.2758|11|
|fista_dc-fista|psnr_full|11|+2.652|[2.5298, 2.7807]|+2.5708|11|
|fista_dc-fista|ssim_roi|11|+0.034343|[0.027595, 0.040915]|+0.03703|11|
|fista_dc-fista|xt_ssim|11|+0.029241|[0.021679, 0.037127]|+0.027153|11|
|fista_dc-fista|hfen_roi|11|-0.014305|[-0.017255, -0.011544]|-0.013688|11|
|fista_dc-fista|anat_heart_psnr_db|11|+0.60788|[0.48807, 0.72624]|+0.62632|11|
|fista_dc-fista|anat_myo_psnr_db|11|+0.78888|[0.63432, 0.93544]|+0.84905|11|
|fista_dc-fista|anat_lv_psnr_db|11|+0.31803|[0.25277, 0.38016]|+0.32589|11|
|fista_dc-fista|weak_nmse_contrib|11|-0.00010148|[-0.00013774, -6.3498e-05]|-0.00012823|11|
|fista_dc-fista|other_nmse_contrib|11|-0.00016044|[-0.00019403, -0.00012691]|-0.00014294|11|
|fista_dc-fista|myo_hfen|11|-0.011844|[-0.01365, -0.010143]|-0.011142|11|
|fista_dc-fista|myo_nmse_contrib|11|-9.2896e-06|[-1.4104e-05, -5.6212e-06]|-5.2657e-06|11|
|fista_dc-fista|nonmyo_nmse_contrib|11|-0.00025263|[-0.00031107, -0.00019062]|-0.00026352|11|
|fista_expected-fista_dc|psnr_roi|11|+3.4927|[3.018, 4.0334]|+3.3036|11|
|fista_expected-fista_dc|psnr_full|11|+8.0075|[7.326, 8.7036]|+7.7986|11|
|fista_expected-fista_dc|ssim_roi|11|+0.038073|[0.031512, 0.044353]|+0.040849|11|
|fista_expected-fista_dc|xt_ssim|11|+0.034435|[0.026424, 0.042476]|+0.034876|11|
|fista_expected-fista_dc|hfen_roi|11|-0.015295|[-0.018752, -0.012046]|-0.016153|11|
|fista_expected-fista_dc|anat_heart_psnr_db|11|+1.4906|[1.1238, 1.8586]|+1.6335|11|
|fista_expected-fista_dc|anat_myo_psnr_db|11|+2.5871|[1.7403, 3.4615]|+2.3407|11|
|fista_expected-fista_dc|anat_lv_psnr_db|11|+0.70023|[0.56464, 0.84614]|+0.70377|11|
|fista_expected-fista_dc|weak_nmse_contrib|11|-0.00010506|[-0.00014164, -6.6012e-05]|-0.00012865|11|
|fista_expected-fista_dc|other_nmse_contrib|11|-0.00028904|[-0.00035425, -0.00022578]|-0.00026387|11|
|fista_expected-fista_dc|myo_hfen|11|-0.016176|[-0.019592, -0.013048]|-0.015874|11|
|fista_expected-fista_dc|myo_nmse_contrib|11|-1.9292e-05|[-3.1011e-05, -1.0673e-05]|-1.0986e-05|11|
|fista_expected-fista_dc|nonmyo_nmse_contrib|11|-0.0003748|[-0.0004567, -0.00028881]|-0.00037819|11|
|harmonic_dc-prompt|psnr_roi|11|-0.52757|[-1.6202, 0.7849]|-0.43206|3|
|harmonic_dc-prompt|psnr_full|11|+0.13896|[-0.27981, 0.61162]|-0.30146|5|
|harmonic_dc-prompt|ssim_roi|11|-0.018527|[-0.030004, -0.0076154]|-0.010558|2|
|harmonic_dc-prompt|xt_ssim|11|-0.018388|[-0.042741, 0.0052238]|-0.017992|3|
|harmonic_dc-prompt|hfen_roi|11|-0.043374|[-0.080483, -0.01091]|-0.019644|7|
|harmonic_dc-prompt|anat_heart_psnr_db|11|-0.25472|[-1.0023, 0.58132]|-0.7285|4|
|harmonic_dc-prompt|anat_myo_psnr_db|11|-0.8981|[-1.3765, -0.37772]|-0.99009|2|
|harmonic_dc-prompt|anat_lv_psnr_db|11|+0.62038|[-0.5017, 1.8279]|-0.02469|5|
|harmonic-prompt|psnr_roi|11|-1.9227|[-3.0601, -0.57285]|-1.8895|2|
|harmonic-prompt|psnr_full|11|-2.4055|[-2.8692, -1.8893]|-2.597|0|
|harmonic-prompt|ssim_roi|11|-0.053359|[-0.071421, -0.03566]|-0.059699|0|
|harmonic-prompt|xt_ssim|11|-0.048799|[-0.079856, -0.019531]|-0.039168|2|
|harmonic-prompt|hfen_roi|11|-0.030209|[-0.066723, 0.001885]|-0.010849|6|
|harmonic-prompt|anat_heart_psnr_db|11|-0.87237|[-1.6002, -0.049003]|-0.98181|3|
|harmonic-prompt|anat_myo_psnr_db|11|-1.6668|[-2.0693, -1.1865]|-1.9213|1|
|harmonic-prompt|anat_lv_psnr_db|11|+0.34875|[-0.74251, 1.5323]|-0.26309|4|
|harmonic-prompt|mean_dice_edes|11|+0.00062884|[-0.0075027, 0.008759]|-0.00055|5|
|harmonic-prompt|lv_dice_edes|11|-0.0045697|[-0.0086074, -0.00055023]|-0.0054731|3|
|harmonic-prompt|myo_dice_edes|11|+0.00051134|[-0.015569, 0.018015]|-0.0032884|4|
|harmonic-prompt|rv_dice_edes|11|+0.0059449|[-0.0022728, 0.015882]|-0.00059288|5|
|harmonic-prompt|lv_myo_hd95_mm|11|-0.084397|[-0.19913, 0]|+0|3|
|harmonic-prompt|lv_hd95_mm|11|-0.065279|[-0.19869, 0.0028497]|+0|1|
|harmonic-prompt|myo_hd95_mm|11|-0.10351|[-0.22603, 0]|+0|3|
|harmonic-prompt|rv_hd95_mm|11|-0.25821|[-0.63513, 0.00071094]|+0|3|
|harmonic-prompt|abs_lv_fac_err_auto_pp|11|+1.4902|[0.59691, 2.3197]|+1.9041|3|
|harmonic-prompt|abs_lv_fac_err_oracle_pp|11|+2.3013|[1.1922, 3.2339]|+2.5653|1|

### 3.0T (n=9)

|Сравнение|Метрика|n|Δ|95% ДИ|Медиана Δ|Побед|
|---|---|---:|---:|---|---:|---:|
|harmonic_expected-prompt|psnr_roi|9|+2.4156|[1.475, 3.3314]|+2.6807|9|
|harmonic_expected-prompt|psnr_full|9|+6.6207|[5.3108, 8.0161]|+7.0477|9|
|harmonic_expected-prompt|ssim_roi|9|+0.022622|[0.014109, 0.031031]|+0.02822|9|
|harmonic_expected-prompt|xt_ssim|9|+0.00071894|[-0.027606, 0.023252]|+0.013046|5|
|harmonic_expected-prompt|hfen_roi|9|-0.058352|[-0.095588, -0.020689]|-0.069671|7|
|harmonic_expected-prompt|anat_heart_psnr_db|9|+2.2751|[1.4173, 3.103]|+2.6481|9|
|harmonic_expected-prompt|anat_myo_psnr_db|9|+0.94928|[-0.59951, 2.2492]|+1.6962|6|
|harmonic_expected-prompt|anat_lv_psnr_db|9|+2.9332|[2.1789, 3.7544]|+2.9882|9|
|fista_expected-prompt|psnr_roi|9|+1.4956|[0.41538, 2.5698]|+1.322|7|
|fista_expected-prompt|psnr_full|9|+5.4617|[4.0804, 6.876]|+5.8762|9|
|fista_expected-prompt|ssim_roi|9|+0.0091205|[-0.0014626, 0.019247]|+0.014573|7|
|fista_expected-prompt|xt_ssim|9|-0.0062144|[-0.032641, 0.017843]|+0.0035833|5|
|fista_expected-prompt|hfen_roi|9|-0.037249|[-0.08003, 0.0037847]|-0.023007|5|
|fista_expected-prompt|anat_heart_psnr_db|9|+1.6515|[0.57062, 2.678]|+1.6844|7|
|fista_expected-prompt|anat_myo_psnr_db|9|+0.33497|[-1.4571, 1.819]|+1.6676|6|
|fista_expected-prompt|anat_lv_psnr_db|9|+2.3655|[1.4841, 3.2326]|+2.3969|9|
|harmonic_expected-fista_expected|psnr_roi|9|+0.91997|[0.58019, 1.2296]|+1.147|9|
|harmonic_expected-fista_expected|psnr_full|9|+1.159|[0.98103, 1.3172]|+1.2167|9|
|harmonic_expected-fista_expected|ssim_roi|9|+0.013501|[0.0093203, 0.017759]|+0.014004|9|
|harmonic_expected-fista_expected|xt_ssim|9|+0.0069334|[-0.0013643, 0.014423]|+0.0094629|7|
|harmonic_expected-fista_expected|hfen_roi|9|-0.021104|[-0.032358, -0.0096806]|-0.026689|7|
|harmonic_expected-fista_expected|anat_heart_psnr_db|9|+0.62363|[0.22423, 0.989]|+0.70635|8|
|harmonic_expected-fista_expected|anat_myo_psnr_db|9|+0.61432|[0.36851, 0.87656]|+0.51366|9|
|harmonic_expected-fista_expected|anat_lv_psnr_db|9|+0.56766|[0.33784, 0.78718]|+0.5913|8|
|harmonic_expected-fista_expected|weak_nmse_contrib|9|-3.9456e-06|[-6.8474e-06, -1.3911e-06]|-1.3066e-06|9|
|harmonic_expected-fista_expected|other_nmse_contrib|9|-0.0001157|[-0.00024956, -3.6889e-05]|-5.7013e-05|8|
|harmonic_expected-fista_expected|myo_hfen|9|-0.011035|[-0.025365, 0.0011475]|-0.0049697|7|
|harmonic_expected-fista_expected|myo_nmse_contrib|9|-5.7308e-06|[-1.0153e-05, -2.1149e-06]|-2.9889e-06|9|
|harmonic_expected-fista_expected|nonmyo_nmse_contrib|9|-0.00011391|[-0.00024314, -3.7789e-05]|-6.1213e-05|9|
|harmonic_dc-fista_dc|psnr_roi|9|+0.71651|[0.38293, 1.0432]|+0.52166|8|
|harmonic_dc-fista_dc|psnr_full|9|+0.69305|[0.4677, 0.90942]|+0.74349|9|
|harmonic_dc-fista_dc|ssim_roi|9|+0.01113|[0.0070518, 0.015673]|+0.010805|9|
|harmonic_dc-fista_dc|xt_ssim|9|+0.0036947|[-0.0047073, 0.012087]|-0.0012828|4|
|harmonic_dc-fista_dc|hfen_roi|9|-0.021591|[-0.032987, -0.0098705]|-0.02883|7|
|harmonic_dc-fista_dc|anat_heart_psnr_db|9|+0.61491|[0.22242, 0.97889]|+0.68977|8|
|harmonic_dc-fista_dc|anat_myo_psnr_db|9|+0.65419|[0.44037, 0.88162]|+0.54554|9|
|harmonic_dc-fista_dc|anat_lv_psnr_db|9|+0.57107|[0.33722, 0.80393]|+0.62182|8|
|harmonic_dc-fista_dc|weak_nmse_contrib|9|+9.9345e-07|[-1.97e-06, 3.9086e-06]|+8.5423e-07|3|
|harmonic_dc-fista_dc|other_nmse_contrib|9|-0.00011449|[-0.00025419, -3.306e-05]|-5.5645e-05|8|
|harmonic_dc-fista_dc|myo_hfen|9|-0.01164|[-0.026104, 0.00064827]|-0.0047299|7|
|harmonic_dc-fista_dc|myo_nmse_contrib|9|-6.3813e-06|[-1.1134e-05, -2.6109e-06]|-3.4591e-06|9|
|harmonic_dc-fista_dc|nonmyo_nmse_contrib|9|-0.00010711|[-0.00024262, -2.8286e-05]|-5.0252e-05|8|
|harmonic-fista|psnr_roi|9|+0.62305|[0.28859, 0.95972]|+0.48494|9|
|harmonic-fista|psnr_full|9|+0.53842|[0.33813, 0.73596]|+0.55377|9|
|harmonic-fista|ssim_roi|9|+0.0073039|[0.0023517, 0.013043]|+0.005723|7|
|harmonic-fista|xt_ssim|9|-0.001941|[-0.013755, 0.0093452]|-0.0072958|4|
|harmonic-fista|hfen_roi|9|-0.02297|[-0.034552, -0.011165]|-0.029844|7|
|harmonic-fista|anat_heart_psnr_db|9|+0.65573|[0.2695, 1.0145]|+0.71173|8|
|harmonic-fista|anat_myo_psnr_db|9|+0.71352|[0.50354, 0.93226]|+0.61866|9|
|harmonic-fista|anat_lv_psnr_db|9|+0.62064|[0.3832, 0.85773]|+0.65466|8|
|harmonic-fista|weak_nmse_contrib|9|+6.6351e-06|[1.2876e-06, 1.2862e-05]|+1.8154e-06|3|
|harmonic-fista|other_nmse_contrib|9|-0.00011764|[-0.00026022, -3.4747e-05]|-5.6335e-05|9|
|harmonic-fista|myo_hfen|9|-0.014032|[-0.028513, -0.0015882]|-0.0068711|7|
|harmonic-fista|myo_nmse_contrib|9|-7.0258e-06|[-1.1892e-05, -3.0929e-06]|-3.8481e-06|9|
|harmonic-fista|nonmyo_nmse_contrib|9|-0.00010398|[-0.00024441, -2.2484e-05]|-4.695e-05|8|
|harmonic-fista|sense_psnr_roi|9|+1.0689|[0.70131, 1.4103]|+1.4239|9|
|harmonic-fista|sense_hfen_roi|9|-0.024441|[-0.035889, -0.012614]|-0.030049|7|
|harmonic-fista|sense_xt_ssim|9|+0.013644|[-4.3746e-06, 0.027758]|+0.016126|5|
|harmonic-fista|complex_psnr|9|+1.0908|[0.72523, 1.4237]|+1.1977|9|
|harmonic-fista|dynamic_complex_psnr|9|+1.0692|[0.65463, 1.4388]|+1.3033|8|
|harmonic-fista|val_k_res|9|-0.037512|[-0.05606, -0.018876]|-0.038267|8|
|harmonic-fista|train_residual|9|-0.00041259|[-0.00065495, -0.00018246]|-0.00038394|7|
|harmonic-fista|myo_sense_psnr|9|+0.71438|[0.47637, 0.96186]|+0.62711|9|
|harmonic-fista|myo_sense_hfen|9|-0.014424|[-0.028881, -0.0019518]|-0.0076112|8|
|harmonic-fista|mean_dice_edes|9|+0.0023521|[-0.00022952, 0.005534]|+0.0011538|7|
|harmonic-fista|lv_dice_edes|9|+0.0019838|[-0.00032285, 0.0043558]|+0.0014686|7|
|harmonic-fista|myo_dice_edes|9|+0.0011766|[-0.0036301, 0.0053207]|+0.0019042|7|
|harmonic-fista|rv_dice_edes|9|+0.0038959|[0.00012665, 0.0094825]|+0.0021246|6|
|harmonic-fista|lv_myo_hd95_mm|9|-0.05787|[-0.17361, 0]|+0|1|
|harmonic-fista|lv_hd95_mm|9|-0.11574|[-0.34722, 0]|+0|1|
|harmonic-fista|myo_hd95_mm|9|+0|[0, 0]|+0|0|
|harmonic-fista|rv_hd95_mm|9|-0.3092|[-0.92761, 0]|+0|1|
|harmonic-fista|abs_lv_fac_err_auto_pp|9|-0.25086|[-0.64385, 0.11058]|-0.22727|5|
|harmonic-fista|abs_lv_fac_err_oracle_pp|9|-0.21902|[-0.64173, 0.2023]|-0.22727|6|
|fista-prompt|psnr_roi|9|+0.44218|[-0.31195, 1.2774]|+0.36912|6|
|fista-prompt|psnr_full|9|+2.3247|[1.0768, 3.8108]|+2.0508|8|
|fista-prompt|ssim_roi|9|-0.024537|[-0.041963, -0.01049]|-0.017153|0|
|fista-prompt|xt_ssim|9|-0.035672|[-0.064044, -0.0087308]|-0.027367|1|
|fista-prompt|hfen_roi|9|-0.027373|[-0.068171, 0.011363]|-0.013718|5|
|fista-prompt|anat_heart_psnr_db|9|+1.2669|[0.27702, 2.2011]|+1.4458|7|
|fista-prompt|anat_myo_psnr_db|9|+0.11416|[-1.6029, 1.4895]|+1.2242|6|
|fista-prompt|anat_lv_psnr_db|9|+2.0309|[1.1299, 2.8956]|+2.2206|8|
|fista-prompt|mean_dice_edes|9|+0.0046111|[-0.0251, 0.029316]|+0.0083833|7|
|fista-prompt|lv_dice_edes|9|+0.0032816|[-0.0032946, 0.0093227]|+0.0037427|7|
|fista-prompt|myo_dice_edes|9|+0.0065564|[-0.0078661, 0.020358]|+0.004914|7|
|fista-prompt|rv_dice_edes|9|+0.0039953|[-0.065038, 0.059374]|+0.014709|6|
|fista-prompt|lv_myo_hd95_mm|9|+0|[0, 0]|+0|0|
|fista-prompt|lv_hd95_mm|9|+0|[0, 0]|+0|0|
|fista-prompt|myo_hd95_mm|9|+0|[0, 0]|+0|0|
|fista-prompt|rv_hd95_mm|9|+0.42343|[-1.4233, 2.9307]|+0|2|
|fista-prompt|abs_lv_fac_err_auto_pp|9|+0.49225|[-0.54326, 1.3551]|+0.89987|2|
|fista-prompt|abs_lv_fac_err_oracle_pp|9|+0.41986|[-0.65333, 1.3099]|+0.71031|2|
|fista_dc-fista|psnr_roi|9|+0.48704|[0.24827, 0.74913]|+0.41849|9|
|fista_dc-fista|psnr_full|9|+1.3182|[0.97913, 1.6822]|+1.2158|9|
|fista_dc-fista|ssim_roi|9|+0.019312|[0.0089388, 0.030881]|+0.01711|9|
|fista_dc-fista|xt_ssim|9|+0.016755|[0.0059002, 0.029832]|+0.0088347|8|
|fista_dc-fista|hfen_roi|9|-0.0042199|[-0.0064329, -0.0023144]|-0.0032892|9|
|fista_dc-fista|anat_heart_psnr_db|9|+0.16291|[0.11168, 0.22126]|+0.13157|9|
|fista_dc-fista|anat_myo_psnr_db|9|+0.14676|[0.10198, 0.19155]|+0.15807|9|
|fista_dc-fista|anat_lv_psnr_db|9|+0.11897|[0.098163, 0.14099]|+0.11321|9|
|fista_dc-fista|weak_nmse_contrib|9|-2.4818e-05|[-4.5329e-05, -7.996e-06]|-7.5709e-06|9|
|fista_dc-fista|other_nmse_contrib|9|-3.6533e-05|[-5.4036e-05, -2.045e-05]|-3.0111e-05|9|
|fista_dc-fista|myo_hfen|9|-0.0036262|[-0.0042689, -0.0030153]|-0.0036194|9|
|fista_dc-fista|myo_nmse_contrib|9|-1.3763e-06|[-2.4078e-06, -5.514e-07]|-6.4873e-07|9|
|fista_dc-fista|nonmyo_nmse_contrib|9|-5.9975e-05|[-9.6403e-05, -2.8442e-05]|-4.6397e-05|9|
|fista_expected-fista_dc|psnr_roi|9|+0.56642|[0.2218, 0.97077]|+0.15988|8|
|fista_expected-fista_dc|psnr_full|9|+1.8189|[0.92039, 2.8297]|+1.2281|9|
|fista_expected-fista_dc|ssim_roi|9|+0.014345|[0.0053115, 0.024546]|+0.010421|8|
|fista_expected-fista_dc|xt_ssim|9|+0.012702|[0.0026005, 0.024559]|+0.0090331|7|
|fista_expected-fista_dc|hfen_roi|9|-0.005656|[-0.0092757, -0.0027042]|-0.0058813|9|
|fista_expected-fista_dc|anat_heart_psnr_db|9|+0.22168|[0.1428, 0.31847]|+0.15314|9|
|fista_expected-fista_dc|anat_myo_psnr_db|9|+0.074038|[-0.020203, 0.19153]|+0.0019715|5|
|fista_expected-fista_dc|anat_lv_psnr_db|9|+0.21562|[0.1623, 0.26971]|+0.20344|9|
|fista_expected-fista_dc|weak_nmse_contrib|9|-1.8297e-05|[-3.7881e-05, -2.1225e-06]|-1.7544e-06|6|
|fista_expected-fista_dc|other_nmse_contrib|9|-4.6227e-05|[-7.0433e-05, -2.3205e-05]|-3.1609e-05|9|
|fista_expected-fista_dc|myo_hfen|9|-0.0089292|[-0.011457, -0.0063563]|-0.0085045|9|
|fista_expected-fista_dc|myo_nmse_contrib|9|-5.182e-07|[-1.6865e-06, 4.1826e-07]|+9.3273e-09|4|
|fista_expected-fista_dc|nonmyo_nmse_contrib|9|-6.4005e-05|[-0.00010548, -2.6912e-05]|-4.432e-05|8|
|harmonic_dc-prompt|psnr_roi|9|+1.6457|[0.93115, 2.4177]|+1.5901|9|
|harmonic_dc-prompt|psnr_full|9|+4.3359|[3.1693, 5.7738]|+4.0724|9|
|harmonic_dc-prompt|ssim_roi|9|+0.005906|[-0.0024161, 0.014273]|+0.0034787|6|
|harmonic_dc-prompt|xt_ssim|9|-0.015222|[-0.041751, 0.0074207]|-0.0073788|4|
|harmonic_dc-prompt|hfen_roi|9|-0.053184|[-0.089426, -0.016713]|-0.064386|6|
|harmonic_dc-prompt|anat_heart_psnr_db|9|+2.0447|[1.2365, 2.8264]|+2.5145|9|
|harmonic_dc-prompt|anat_myo_psnr_db|9|+0.91512|[-0.63231, 2.1909]|+1.562|6|
|harmonic_dc-prompt|anat_lv_psnr_db|9|+2.721|[1.9828, 3.5185]|+2.8153|9|
|harmonic-prompt|psnr_roi|9|+1.0652|[0.3582, 1.8514]|+0.67262|7|
|harmonic-prompt|psnr_full|9|+2.8631|[1.5162, 4.445]|+2.2908|9|
|harmonic-prompt|ssim_roi|9|-0.017233|[-0.036697, -0.00062636]|-0.0093305|4|
|harmonic-prompt|xt_ssim|9|-0.037613|[-0.071549, -0.0075812]|-0.016934|2|
|harmonic-prompt|hfen_roi|9|-0.050343|[-0.085054, -0.015232]|-0.063519|6|
|harmonic-prompt|anat_heart_psnr_db|9|+1.9226|[1.153, 2.6691]|+2.4412|9|
|harmonic-prompt|anat_myo_psnr_db|9|+0.82769|[-0.70079, 2.0842]|+1.4111|6|
|harmonic-prompt|anat_lv_psnr_db|9|+2.6516|[1.9172, 3.4446]|+2.7466|9|
|harmonic-prompt|mean_dice_edes|9|+0.0069632|[-0.020057, 0.029699]|+0.0089444|8|
|harmonic-prompt|lv_dice_edes|9|+0.0052654|[-0.00076818, 0.011475]|+0.0051932|7|
|harmonic-prompt|myo_dice_edes|9|+0.007733|[-0.003803, 0.017556]|+0.0093903|7|
|harmonic-prompt|rv_dice_edes|9|+0.0078912|[-0.056403, 0.061289]|+0.014548|6|
|harmonic-prompt|lv_myo_hd95_mm|9|-0.05787|[-0.17361, 0]|+0|1|
|harmonic-prompt|lv_hd95_mm|9|-0.11574|[-0.34722, 0]|+0|1|
|harmonic-prompt|myo_hd95_mm|9|+0|[0, 0]|+0|0|
|harmonic-prompt|rv_hd95_mm|9|+0.11422|[-1.4233, 2.0031]|+0|2|
|harmonic-prompt|abs_lv_fac_err_auto_pp|9|+0.24139|[-0.72759, 1.0445]|+0.92611|3|
|harmonic-prompt|abs_lv_fac_err_oracle_pp|9|+0.20084|[-0.82338, 1.056]|+0.92611|3|
