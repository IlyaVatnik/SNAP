# SNAP — моделирование SNAP-микрорезонаторов

**SNAP** (Surface Nanoscale Axial Photonics) — Python-библиотека для численного моделирования микрорезонаторов
на мод шепчущей галереи (WGM), которые образуются при нанометровой вариации эффективного радиуса оптического
волокна. Библиотека покрывает весь путь: от профиля радиуса до спектра пропускания, от лазерной записи профиля
CO₂-лазером до тепловой и нелинейной динамики резонатора.

Что умеет библиотека:

| Задача | Модуль |
|---|---|
| Аксиальные моды, FSR, D_int, спектрограммы пропускания для заданного профиля ERV(z) | `SNAP_model.py` |
| Пропускание при связи с одним или двумя микроволокнами-тейперами | `SNAP_model.py` |
| Нестационарный нагрев волокна/капилляра: CO₂-лазер, накачка резонансной моды, свет в сердцевине | `SNAP_ThermalModel.py` |
| Термооптическая перестройка резонансов во времени, тепловая бистабильность, быстрое сканирование | `SNAP_ThermalModel.py` |
| Оценка ERV, возникающей при отжиге стекла (релаксация напряжений) | `SNAP_ThermalModel.py` |
| Запись ERV CO₂-лазером: модель отклика, ошибки записи, обратная задача (план выстрелов), экспорт в ImpulseMaker | `modification_model.py` |
| Порог модуляционной неустойчивости / генерации трёхмодового гребня | `SNAP_MI_threshold.py` |
| Резонансные длины волн WGM по азимутальному и радиальному числам (m, p), дисперсия | `QuantumNumbersStructure.py` |
| Точные резонансы и поля цилиндра и капилляра (уравнения на функциях Бесселя) | `Numerical_resonances_wavelengths_capillary_and_cylinder.py`, `Field_distribution_for_capillary.py` |
| Подгонка модели к экспериментальной спектрограмме | `SNAP_comparing_num_and_exp.py` |
| Интерактивный разбор экспериментального спектра по модовым семействам | `AnalyzeResonancesGraphically.py` |
| Параметры материалов (кварц, сапфир, корунд, теллурит) | `media_params/` |

---

## Содержание

1. [Установка](#установка)
2. [Конвенции и единицы](#конвенции-и-единицы)
   - [Переход на мм (декабрь 2026)](#переход-на-мм-декабрь-2026)
3. [SNAP_model — моды и спектры пропускания](#snap_model--моды-и-спектры-пропускания)
4. [SNAP_ThermalModel — тепловая и термооптическая модель](#snap_thermalmodel--тепловая-и-термооптическая-модель)
5. [modification_model — запись профиля CO₂-лазером](#modification_model--запись-профиля-co2-лазером)
6. [SNAP_MI_threshold — нелинейность и порог МН](#snap_mi_threshold--нелинейность-и-порог-мн)
7. [Структура WGM-спектра по квантовым числам](#структура-wgm-спектра-по-квантовым-числам)
8. [Цилиндр и капилляр: точные резонансы и поля](#цилиндр-и-капилляр-точные-резонансы-и-поля)
9. [Сравнение с экспериментом](#сравнение-с-экспериментом)
10. [Материалы (media_params)](#материалы-media_params)
11. [Примеры](#примеры)
12. [Известные ограничения](#известные-ограничения)
13. [Литература](#литература)

---

## Установка

Библиотека не оформлена как pip-пакет: репозиторий клонируется в папку с именем `SNAP`, а родительская папка
должна быть в `sys.path` (или в `PYTHONPATH`). Тогда модули импортируются как пакет:

```bash
git clone https://github.com/IlyaVatnik/SNAP.git SNAP
```

```python
from SNAP import SNAP_model, SNAP_ThermalModel, modification_model
```

Зависимости:

| Пакет | Где нужен |
|---|---|
| `numpy`, `scipy`, `matplotlib` | везде |
| `numba` | необязателен; ускоряет вспомогательный решатель `SNAP_ThermalModel` (основной решатель работает без него) |
| `bottleneck` | необязателен; ускоряет суммирование в функциях Грина `SNAP_model` |
| `SNAP_experiment` (отдельный модуль, в репозиторий не входит) | `SNAP_comparing_num_and_exp`, примеры в `examples/find SNAP params from exp` |

```bash
pip install numpy scipy matplotlib
pip install numba bottleneck   # необязательно
```

---

## Конвенции и единицы

### Эффективная вариация радиуса (ERV)

Во всей библиотеке используется конвенция

$$
\frac{\Delta\lambda}{\lambda_0} = \frac{\Delta r_\text{eff}}{n\,r_0},
$$

т. е. ERV — это сдвиг резонансной длины волны, пересчитанный в нанометры радиуса с учётом показателя преломления.
В этой же конвенции заданы экспериментальные данные (шкала «Variation» на спектрограммах, калибровка выстрелов
CO₂-лазера). В конвенции статьи Sumetsky 2012 (Δλ/λ = Δr_eff/r₀) все значения ERV были бы в n ≈ 1.44 раза меньше.

Потенциал уравнения Шрёдингера:

$$
\frac{d^2\Psi}{dz^2} + \left[E - U(z)\right]\Psi = 0,\qquad
U(z) = -2k_0^2\,\frac{\mathrm{ERV}(z)}{r_0\,n},\qquad
E = -2k_0^2\,\frac{\lambda-\lambda_0}{\lambda_0},\qquad k_0=\frac{2\pi n}{\lambda_0}.
$$

### Единицы

Во всех моделях резонатора (`SNAP_model`, `SNAP_ThermalModel`, `modification_model`, `SNAP_MI_threshold`)
**все длины задаются в мм**, а профиль резонатора — **всегда ERV в нм**:

| Величина | Единицы |
|---|---|
| координата вдоль волокна (x, z), ширины профилей, положение тейпера, шаги сеток, ширина выстрела, ошибки позиционирования | мм |
| радиус волокна (`R_0`, `r_out`, `r_in`, `RadiusFiber`) | мм |
| ERV | нм |
| длина волны, ширина резонанса `res_width` (HWHM) | нм |
| параметры тейпера в `SNAP_model`: C², Re D, Im D | 1/мм |
| параметры тейпера в `SNAP_MI_threshold` и `SNAP_ThermalModel`: C², Im D | мм/с |
| потери δ₀, δ_c, Γ | 1/с |
| длины мод L_q | мм; эффективный объём моды — мм³ |
| FSR, D_int | ГГц в `SNAP_model.get_FSR/get_Dint`, МГц на графиках, Гц в `modification_model` |
| температура, время, мощность | °C, с, Вт |

Исключение — аналитические модули структуры WGM-спектра (`QuantumNumbersStructure.py`,
`Numerical_resonances_wavelengths_capillary_and_cylinder.py`, `Field_distribution_for_capillary.py`,
`Radial distributions.py`): они не связаны с моделью ERV и сохраняют свои единицы (радиус в нм или мкм,
см. описания функций).

### Переход на мм (декабрь 2026)

`SNAP_model` 3.0, `modification_model` 2.0 и `SNAP_MI_threshold` 3.0 раньше работали в мкм. Как перевести
старый скрипт:

| Было | Стало |
|---|---|
| `SNAP_model.SNAP(x_um, ERV, ..., R_0=62.5)` | `SNAP(x_um*1e-3, ERV, ..., R_0=62.5e-3)` |
| `set_taper_params(ReD=2e-4, ImD_exc=1e-4, Csquared=1e-2)` (1/мкм) | `set_taper_params(ReD=0.2, ImD_exc=0.1, Csquared=10)` (1/мм, ×1000) |
| `mode_lengths` в мкм, групповая задержка `get_delay(z1_um, z2_um, λ)` | `mode_lengths` в мм, `get_delay(z1_mm, z2_mm, λ)` (результат по-прежнему в нс) |
| `modification_model`: `make_grid(10000, 5)`, `make_plan(x, F, 8000, ...)`, `pos_error=0.5`, `approach_um=100` | `make_grid(10, 0.005)`, `make_plan(x, F, 8, ...)`, `pos_error=0.5e-3`, `approach_mm=0.1` |
| `info['min_spacing_um']`, колонка `z_um` в csv-плане | `info['min_spacing_mm']`, колонка `z_mm` |
| `SNAP_MI_threshold`: `'z_dr'` (мкм), `'dr'` (Δr, мкм), `'Z_taper'`, `'CouplingWidth'`, `'RadiusFiber'` в мкм, `'C2'`, `'ImD'` в мкм/с | `'z_ERV'` (мм), `'ERV'` (нм, ERV = n·Δr), длины в мм, `'C2'`, `'ImD'` в мм/с |

Численные результаты при этом не меняются: для всех трёх модулей это проверено сравнением старой и новой
версий (спектрограммы, моды, планы выстрелов, пороги совпадают до машинной точности).

---

## SNAP_model — моды и спектры пропускания

Класс `SNAP` решает одномерное уравнение Шрёдингера для заданного профиля ERV(z) и вычисляет пропускание
микроволокна-тейпера, касающегося резонатора в точке z, через функцию Грина (локальный подход
Sumetsky 2012 и Vitullo et al. 2020).

### Что вычисляется

- **Собственные моды:** аксиальные моды (длины волн и распределения Z_q(z)). Гамильтониан трёхдиагональный,
  поэтому используется `scipy.linalg.eigh_tridiagonal` и считаются только связанные состояния (E < 0) — это
  быстро даже для десятков тысяч узлов.
- **Неравномерная сетка:** x может иметь переменный шаг (мелкий в области резонатора и крупный на хвостах).
  Оператор −d²/dx² дискретизуется трёхточечной схемой для неравномерной сетки и симметризуется весами
  ячеек, нормировка мод ∫Z²dx = 1 учитывает переменный шаг.
- **Длины мод** L_q = ∫Z_q² dz.
- **Аксиальный FSR** между соседними модами и **интегральная дисперсия** D_int относительно моды накачки.
- **Спектрограмма пропускания** T(λ, z) — как при сканировании тейпера вдоль волокна:

  $$S(\lambda,z) = S_0 - \frac{i\,C^2\,G(z,z,\lambda)}{1 + D\,G(z,z,\lambda)},\qquad T=|S|^2,$$

  где G — функция Грина резонатора, S₀ = |S₀|·e^{iπφ} — нерезонансное пропускание тейпера, C² — параметр
  связи, D = Re D + i·Im D — сдвиг и уширение, вносимые тейпером. Минимально допустимая Im D, при которой
  сохраняется энергия, вычисляется автоматически (`min_imag_D`), пользователь задаёт добавочную `ImD_exc`.
- **Пропускание между двумя тейперами** (входной в точке x₀, выходной сканируется): точное решение уравнения
  Дайсона для двух точечных возмущений. Для однородного волокна совпадает с Yang & Sumetsky 2020.
- **Критическая связь:** `critical_Csquared`, `critical_Csquared_1`, `critical_Csquared_2`.
- **Групповая задержка** между двумя точками (`get_delay`).

### Пример

```python
import numpy as np
from SNAP import SNAP_model

x = np.linspace(-1, 1, 600)                                  # мм
ERV = np.where(abs(x) < 0.16, 10*(1 - (x/0.16)**2), 0)      # нм, парабола глубиной 10 нм
lambda_0 = 1550
R_0 = 62.5e-3                                                # мм
wavelengths = np.arange(lambda_0 - 0.01, lambda_0*(1 + 10e-6/R_0*1.2), 1e-4)

snap = SNAP_model.SNAP(x, ERV, wavelengths, lambda_0=lambda_0,
                       res_width=1e-4, R_0=R_0, refractive_index=1.444)
snap.set_taper_params(absS=np.sqrt(0.8), phaseS=0.0, ReD=0.0, ImD_exc=0.0, Csquared=0.01)  # 1/мм

mode_wavelengths, mode_distribs = snap.find_modes()   # нм; распределения нормированы на max|Z|=1
snap.calculate_mode_lengths()                          # snap.mode_lengths, мм
FSR = snap.get_FSR()                                   # ГГц, между модами q и q+1
Dint = snap.get_Dint(pump_mode=2)                      # ГГц

snap.plot_spectrogram(scale='log', plot_ERV=True)      # T(λ, z) с осью ERV справа
snap.plot_spectrum(0, scale='log')                     # спектр при тейпере в z = 0
snap.plot_FSR(); snap.plot_Dint(pump_mode=2)
snap.save('model.pkl')                                 # pickle; загрузка: SNAP_model.load_model
```

### Основной API класса `SNAP`

| Метод | Назначение |
|---|---|
| `SNAP(x, ERV, Wavelengths, lambda_0, taper_absS, taper_phaseS, taper_ReD, taper_ImD_exc, taper_Csquared, res_width, R_0, refractive_index)` | создание модели; сетка `x` (мм) может быть неравномерной |
| `set_fiber_params(res_width, R_0, n)` / `get_fiber_params()` | параметры волокна (сбрасывают кэш мод) |
| `set_taper_params(absS, phaseS, ReD, ImD_exc, Csquared)` / `get_taper_params()` / `print_taper_params()` | параметры тейпера (1/мм); `phaseS` — в долях π |
| `set_only_bound_states(flag)` | `False` — учитывать все состояния «ящика» (нужно у λ₀ и ниже, напр. для однородного волокна) |
| `solve_Shrodinger(normalized_on_integral, only_bound_states)` | собственные значения и векторы |
| `find_modes(plot_at_spectrogram)` | длины волн и профили мод |
| `calculate_mode_lengths()` | эффективные длины мод, мм |
| `get_FSR(number_of_modes)`, `get_Dint(pump_mode, number_of_modes)` | FSR и D_int, ГГц |
| `plot_FSR`, `plot_Dint` | графики в МГц |
| `derive_transmission(show_progress)` | спектрограмма T(λ, z) для одного тейпера |
| `derive_transmission_2_tapers(x_0, S12_0)` | |S₁₂|² для двух тейперов |
| `GreenFunction`, `GreenFunctionXX` | функция Грина G(x₁, x₂, λ), G(x, x, λ) |
| `D()`, `S()`, `min_imag_D()`, `critical_Csquared*()` | вспомогательные величины теории связи |
| `get_spectrum(x)`, `plot_spectrum`, `plot_spectrogram`, `plot_ERV` | выборка и графики |
| `get_delay(z1, z2, wavelength)` | групповая задержка (нс) между z1 и z2 (мм) |
| `save(f_name)`, `SNAP.loader(f_name)`, `load_model(file_name)` | сохранение и загрузка |

---

## SNAP_ThermalModel — тепловая и термооптическая модель

Класс `SNAP_ThermalModel` решает одномерное нестационарное уравнение теплопроводности вдоль волокна
(сплошного или капилляра) и одновременно пересчитывает спектр мод SNAP-резонатора по текущему распределению
температуры. Используется для моделирования нагрева CO₂-лазером, теплового самосдвига резонанса при накачке,
быстрого сканирования лазера по моде, нагрева легированной сердцевины и оценки ERV после отжига.

### Физическая модель

$$
\rho C_p(T)\,\frac{\partial T}{\partial t} = \frac{\partial}{\partial x}\!\left(k(T)\frac{\partial T}{\partial x}\right)
+ Q(x,t) - \frac{2r_\text{out}}{r_\text{out}^2-r_\text{in}^2}\left[h(T)\,(T-T_b) + \varepsilon\sigma\left(T^4-T_b^4\right)\right]
$$

- **Численная схема:** Кранк–Николсон, трёхточечная аппроксимация второго порядка на **неравномерной** сетке;
  трёхдиагональная матрица один раз LU-раскладывается (LAPACK `dgttrf`), каждый шаг — один вызов `dgttrs`.
- **Свойства, зависящие от температуры:** C_p(T), k(T) и коэффициент серости ε(T) (если заданы в файле материала;
  включается флагом `temperature_dependent_properties=True`, по умолчанию включено).
- **Граничные условия:** Дирихле (`T = T_bound`) или Нейман (`dT/dx = 0`) отдельно для каждого конца.
- **Потери:** теплоотдача в воздух (`heat_exchange`: по умолчанию `'air'` — h(T) неподвижного воздуха для цилиндра
  диаметром 2·r_out, `'constant'` — константа из файла материала, число в Вт/(мм²·К) или функция T), излучение, активное охлаждение концов
  (`set_active_cooling`).
- **Источники тепла** (можно комбинировать):
  - **внешний CO₂-лазер** — гауссово пятно с радиусами по 1/e² поперёк и вдоль волокна, сдвиг луча
    поперёк волокна, доля поглощённой мощности (по Френелю, 0.83 для неполяризованного света на кварце);
    положение и мощность — функции времени (сканирование пятна);
  - **поглощение резонансного света накачки** в моде SNAP: амплитуда поля из стационарного решения
    с потерями δ₀ и связью δ_c, источник ∝ |Ψ_q(x)|²; длина волны накачки задаётся явно или
    «привязывается» к резонансу с заданной отстройкой;
  - **вторичная накачка** другой моды;
  - **потери в тейпере** (точечный источник в месте касания);
  - **свет в легированной сердцевине** — экспоненциальное поглощение (дБ/м) на участке активной сердцевины,
    с учётом пропускания сварки и поглощения из возбуждённого состояния.
- **Термооптический сдвиг:** ERV(x, t) = ERV₀(x) + (T − T_b)·(dn/dT-коэффициент)·r. На каждом шаге решается
  уравнение Шрёдингера на плотной сетке `x_ERV` и сохраняется положение всех резонансов.
- **Отжиг:** `estimate_ERV_through_relaxation()` оценивает необратимую ERV, возникающую при нагреве выше
  T_annealing − 200 °C, по накопленной релаксации напряжений с временем τ(T) = η(T)/E
  (вязкость кварца по Doremus 2002) и насыщением ERV из калибровки выстрелов.
  Насыщение пропорционально радиусу волокна (распухание из-за изменения плотности), `get_ERV_max()`;
  для капилляра — два варианта распухания стенки (`swelling='uniform'` или `'outward'`).
- **Капилляр:** при r_in > 0 источники тепла и потери считаются на площадь стенки π(r_out² − r_in²);
  температура по сечению стенки считается однородной (см. `CO2_modification.md`).

### Сетки

Тепловая задача обычно требует длинного образца (десятки–сотни мм), а моды — мелкого шага в области резонатора.
Для этого есть функции построения составных сеток:

| Функция | Сетка |
|---|---|
| `make_even_grids(x_min, x_max, x_ERV_init, ERV_0_init, ERV_x_step, thermal_x_step)` | равномерная тепловая + отдельная сетка ERV |
| `make_uneven_grids(...)` | мелкий шаг в области ERV, крупный снаружи |
| `make_graded_grids(..., max_step=0.2, growth=1.05)` | шаг растёт геометрически от области ERV до `max_step` — в разы меньше узлов без потери точности |

### Пятно CO₂-лазера

- `CO2_laser_spot_after_propogating(distance)` — радиус гауссова пучка 10.6 мкм после свободного распространения.
- `CO2_laser_spot_after_cylindrical_lens(distance, defocusing_shift, lens_focus=22)` — радиусы пятна
  в двух направлениях после цилиндрической линзы, с учётом расфокусировки.

### Пример: нагрев CO₂-лазером

```python
import numpy as np
from SNAP import SNAP_ThermalModel as TM

L = 300                                   # мм, половина длины образца
x_ERV_init = np.arange(-0.5, 0.5, 0.1)    # мм
ERV_0_init = np.zeros(len(x_ERV_init))    # нм
x, x_ERV, ERV_0 = TM.make_uneven_grids(-L, L, x_ERV_init, ERV_0_init, 0.1, 0.1)

model = TM.SNAP_ThermalModel(x, T_0=np.full(len(x), 20.0), T_bound=20,
                             r_out=2, r_in=0, medium_name='fused_silica')

spot, _ = TM.CO2_laser_spot_after_propogating(distance_propagated=500)
times = np.arange(0, 10, 1.0)                            # с
model.set_external_CO2_laser_parameters(times, powers=np.full(len(times), 9.8),
                                        positions=np.zeros(len(times)),
                                        spot_radius_y=spot, shift_y=0, spot_radius_z=spot)
model.set_SNAP_parameters(x_ERV, ERV_0, intristic_losses=0, lambda_0=1550)
model.set_taper_parameters(taper_position=0, taper_C2=0, taper_ImD=0, taper_losses=0)

T_dynamics, resonances_dynamics = model.solve_full_system(dt=0.5e-3)
model.plot_T_max_dynamics(); model.plot_T(5)
model.save_model('model.model')                          # загрузка: TM.load_model
```

### Пример: накачка резонансной моды

```python
model.set_SNAP_parameters(x_ERV, ERV_0, intristic_losses=intristic_losses, lambda_0=1550)
model.set_taper_parameters(taper_position=0.04, taper_C2=25e9, taper_ImD=25e9, taper_losses=0.05)
model.set_pump_parameters(times, pump_powers, wavelengths=pump_wavelengths)   # явная развёртка λ(t)
# или: model.set_pump_parameters(times, pump_powers, detunings=..., mode_to_pump=0)  # слежение за резонансом
model.set_active_cooling(active_heat_exchange=10e-6, active_cooling_length=3)  # необязательно
model.solve_full_system(dt=1e-5)
model.plot_modes_dynamics(xaxis='times')
```

### Основной API

| Метод / функция | Назначение |
|---|---|
| `SNAP_ThermalModel(x, T_0, r_out, r_in, medium_name, T_bound, absorption, boundary_left, boundary_right, emissivity, temperature_dependent_properties, heat_exchange)` | создание модели; `absorption` — эффективное поглощение в 1/мм (напр. с учётом водяной плёнки) |
| `set_SNAP_parameters(x_ERV, ERV_0, intristic_losses, lambda_0, refractive_index=None, mode_depth=2e-3)` | профиль резонатора и собственные потери (1/с); показатель преломления по умолчанию берётся из материала, `mode_depth` (мм) задаёт эффективную площадь моды S_eff = 2π·r_out·mode_depth |
| `set_taper_parameters(taper_position, taper_C2, taper_ImD, taper_losses)` | тейпер (позиция в мм) |
| `set_deltas(delta_0, delta_c)` | задать потери и связь напрямую вместо расчёта по тейперу |
| `set_external_CO2_laser_parameters(...)` | CO₂-лазер |
| `set_pump_parameters(...)`, `set_secondary_pump_parameters(...)` | резонансная накачка |
| `set_core_heating_parameters(...)` | нагрев сердцевины |
| `set_active_cooling(...)` | активное охлаждение концов |
| `solve_full_system(dt, log)` | полный расчёт; результат в `T_dynamics`, `resonances_dynamics` |
| `solve_temper_model_with_source(dt, t_max, T, source)` | только тепловая задача с заданным источником |
| `solve_Shrodinger(ERV)`, `get_ERV_at_T(T)`, `get_modes_at_T(T, mode_resolution_x)` | ERV и моды при заданном распределении температуры (`T=None` — исходный профиль); `mode_resolution_x` — шаг более плотной сетки для мод, мм |
| `get_modes_dynamics(mode_resolution_x)` | резонансы на каждом шаге рассчитанной динамики `T_dynamics` |
| `calculate_deltas`, `calculate_V_eff` | δ₀, δ_c и эффективный объём моды |
| `get_transmission`, `get_amplitude` | стационарное пропускание и амплитуда в моде |
| `estimate_ERV_through_relaxation(ERV_max, swelling)`, `get_ERV_max(swelling)` | ERV от отжига (финальная и во времени); насыщение ERV |
| `plot_T`, `plot_T_max_dynamics`, `plot_T_dynamics` (GIF), `plot_modes_distribs`, `plot_modes_dynamics`, `plot_pump_dynamics` | графики |
| `save_model`, `load_model`, `load_results` | сохранение |
| `get_FSR`, `get_Dint`, `get_synchronism`, `get_Dint_dynamics`, `plot_Dint_dynamics` | дисперсия резонансов и её изменение при нагреве |

---

## modification_model — запись профиля CO₂-лазером

Модуль описывает запись ERV на волокне серией коротких выстрелов CO₂-лазера и решает обратную задачу:
какие выстрелы нужны, чтобы получить заданный профиль. Аналитика резонатора выполняется тем же решателем
`SNAP_model`.

### Возможности

- **Отклик на выстрелы** (`ShotResponse`): ERV после N выстрелов в одну точку,
  аппроксимация насыщения ΔR(N) = R_s(1 − e^{−N/N₀}). Калибровка загружается из
  `modification_response/shot_response.csv` (по умолчанию: 100 мс, 6.8 Вт, R_s ≈ 10.6 нм, N₀ ≈ 39,
  первый выстрел ≈ 0.27 нм) или из калибровочного файла ImpulseMaker `*.mjen`.
- **Модель записи:** локальная доза — сумма гауссиан (FWHM дозы одного выстрела по умолчанию 0.032 мм, `SHOT_FWHM`; ширина ERV больше из-за насыщения) с весами,
  ERV = F(доза), где F — кривая насыщения.
- **Ошибки записи** (`apply_writing_errors`):
  - случайный разброс дозы и положения каждого выстрела;
  - медленный дрейф дозы вдоль z с заданной длиной корреляции;
  - дрейф мощности лазера во времени (процесс Орнштейна–Уленбека, измеренные σ ≈ 0.5 %, τ ≈ 60 с)
    с чувствительностью дозы к мощности d ln D / d ln P ≈ 35 (оценка по тепловой модели и вязкости кварца);
  - запись в несколько чередующихся проходов с ошибкой перепозиционирования и дозы каждого прохода;
  - периодическая ошибка ходового винта столика.
- **Статистика мощности лазера** из лога измерителя Thorlabs (`laser_power_stats`).
- **Целевой профиль:** парабола на пьедестале с заданным аксиальным FSR; связь глубины и FSR
  (`required_depth`, `harmonic_FSR`), собственный наклон волокна (`fiber_tilt`).
- **Обратная задача:** плотность выстрелов → план
  - **A** — по одному выстрелу в точку, переменный шаг (округление до шага столика);
  - **B** — фиксированная сетка позиций, целое число выстрелов в каждой (диффузия ошибки).
- **Экспорт плана:** CSV для любой программы управления столиком и файл ImpulseMaker `*.ims`
  (режим «Point by point», с подходами перед каждым проходом).
- **Анализ результата** (`analyse_modes`): локализация мод в области, FSR каждой пары мод,
  максимальное отклонение от целевого FSR и число мод подряд в пределах допуска.

### Пример: парабола с FSR 60 МГц

```python
from SNAP import modification_model as mm

print(mm.default_response())                  # параметры калибровки

x = mm.make_grid(L=10, dx=0.005)              # мм
shots, target, info = mm.make_plan(x, FSR_Hz=60e6, l=5, pedestal=0.3, kind='A')  # l в мм
print(info)                                   # глубина, число выстрелов, шаги, время записи

# моделирование записи с ошибками
z, w, t = mm.apply_writing_errors(shots, amp_error=0.01, pos_error=0.5e-3,          # мм
                                  power_drift=mm.LASER_POWER_STD, n_passes=4, pass_pos_error=1e-3)
ERV = mm.written_erv(x, z, w)

snap = mm.make_SNAP(x, ERV, lambda_0=1550, R_0=62.5e-3, n=1.444)
res = mm.analyse_modes(snap, region=(-2.5, 2.5), FSR_target=60e6, tol=0.10)
print(res['max_dev'], res['n_in_tolerance'])

# экспорт
mm.save_plan_csv('plan.csv', shots, n_passes=4, z_origin_mm=25.0)
mm.save_plan_ims('plan.ims', shots, laser_power=19, n_passes=4, z_origin_mm=25.0)
```

Физика записи, параметры лазера и фокусировки, калибровка и допуски (мощность, фокус, паузы) — в
[`CO2_modification.md`](CO2_modification.md).

Полная постановка задачи, расчёт допусков методом Монте-Карло и отчёт — в
`examples/Modification/making parabola/` (`README.md`, `report.md`, `run_passes.py`, `run_montecarlo.py`,
`run_spectra.py`).

> Файл `*.ims` нельзя запускать в режиме «Slice by slice»: он пересортирует строки и меняет направление проходов.

---

## SNAP_MI_threshold — нелинейность и порог МН

Класс `SNAP_nonlinear_system` вычисляет пороги керровских нелинейных эффектов в SNAP-резонаторе
(теория Kolesnikova & Vatnik 2023):

- азимутальный резонанс с учётом материальной и геометрической дисперсии (решение уравнения на нулях Эйри);
- аксиальные моды для заданного профиля Δr(z) (интерполяция на сетку `dim_space` точек);
- радиальные интегралы перекрытия по функциям Эйри, эффективные длина и объём моды накачки;
- пересчёт параметров тейпера (C², Im D) ↔ потерь (δ₀, δ_c) с гауссовой функцией связи вдоль z;
- нелинейный коэффициент g₀ и пороговая мощность нелинейного сдвига;
- **минимальный порог модуляционной неустойчивости** по всем парам боковых мод q₀ ± μ (μ ≤ `mu_max`)
  на сетке мощностей до `P_max` — то есть порог генерации трёх-/многомодового гребня;
- FSR и D_int аксиальных мод.

```python
from SNAP import SNAP_MI_threshold

params = {'Gamma': 3e6, 'Z_taper': 0.02, 'q0': 2, 'mu_max': 4, 'P_max': 1,
          'm_val': 354, 'CouplingWidth': 1e-3, 'RadiusFiber': 62.5e-3,   # мм
          'z_ERV': z_ERV, 'ERV': ERV,        # мм и нм
          'C2': 25e6, 'ImD': 25e6}           # мм/с; вместо них можно задать 'delta_0', 'delta_c'
system = SNAP_MI_threshold.SNAP_nonlinear_system(params, dim_space=2**10)
system.calculate_modes()
min_threshold, mu_min, P_nl = system.find_min_positive_threshold()
```

Атрибуты `z`, `ERV`, `Z_taper`, `CouplingWidth`, `RadiusFiber`, `C2`, `ImD`, `L_eff_q0`, `V_eff_q0` доступны
в мм (мм/с, мм³); внутри расчёт ведётся в мкм, как и раньше. Вариация радиуса в потенциале берётся как ERV/n.

Нумерация мод: q = 0 — мода с наименьшей длиной волны (обратно к `SNAP_model`, где q = 0 — фундаментальная
мода с наибольшей длиной волны).

---

## Структура WGM-спектра по квантовым числам

`QuantumNumbersStructure.py` — резонансные длины волн мод шепчущей галереи по аналитическим
формулам Demchenko & Gorodetsky 2013:

- `lambda_m_p_cylinder(m, p, polarization, n, R_0, dispersion, medium, simplified, temperature)` — цилиндр (формула A3);
- `lambda_m_p_spheroid(...)` — сфероид;
- `lambda_m_p_simplified(...)` — упрощённая формула (Hamidfar et al. 2018);
- дисперсия по формуле Селлмейера (`SiO2`, `MgF2`, `TZNL`) и температурная поправка;
- класс `Resonances` — все семейства (TE/TM, p = 1…p_max) в заданном диапазоне длин волн, график
  и интегральная дисперсия по азимутальному числу;
- класс `Fitter` — подгонка радиуса волокна (и др.) к экспериментальному набору резонансов, с FFT-фильтром
  и переборным оптимизатором.

`AnalyzeResonancesGraphically.py` — интерактивное окно matplotlib со слайдерами: накладывает теоретическую
структуру мод на экспериментальный спектр и подбирает радиус/температуру вручную.

`Radial distributions.py` — радиальное распределение поля WGM по функциям Эйри (Demchenko & Gorodetsky,
ф-ла 23); пример `examples/radial distributions` считает долю энергии в воздухе и в материале.

---

## Цилиндр и капилляр: точные резонансы и поля

На основе Meldrum & Marsiglio (капиллярные микрофлюидные сенсоры):

- `resonance_cylinder(R, n_mat, n2, m, p, pol, dispersion, plot_eigen_eq, sellmeier_coeffs)` — резонанс
  сплошного цилиндра из точного характеристического уравнения (функции Бесселя и Ханкеля);
- `resonance_capillary(R1, R2, n1, n_mat, n3, m, p, pol, ...)` — резонанс капилляра
  (внутренняя среда n1, стенка n_mat, внешняя среда n3), TE/TM;
- `RefInd`, `SellmeierCoefficientsCalculating(material, T)` — показатель преломления по Селлмейеру с учётом температуры;
- `E_capillary(...)` (`Field_distribution_for_capillary.py`) — радиальное распределение поля в капилляре
  для найденного резонанса.

---

## Сравнение с экспериментом

`SNAP_comparing_num_and_exp.py` подгоняет модель к экспериментальной спектрограмме (данные загружаются модулем
`SNAP_experiment`, в репозиторий не входит). Координаты — в мм; если `SNAP_experiment` отдаёт x в мкм,
переведите их сразу после загрузки (`SNAP_exp.x = SNAP_exp.x*1e-3`), как сделано в примерах:

- `optimize_taper_params(...)` — параметры тейпера (|S₀|, φ, Re D, Im D, C²) по всей спектрограмме;
- `optimize_ERV_shape_by_modes(...)` — форма ERV по положению мод;
- `optimize_ERV_shape_by_whole_transmission(...)` — форма ERV по всей спектрограмме;
- согласование положения ERV по центру масс спектрограммы.

Готовые сценарии — в `examples/find SNAP params from exp/` (извлечение ERV, параметров тейпера,
δ₀ и δ_c из сигнала LUNA, итеративная подгонка всех параметров).

---

## Материалы (media_params)

Параметры материала подключаются в `SNAP_ThermalModel` по имени файла (`medium_name='fused_silica'`).

| Файл | Содержимое |
|---|---|
| `fused_silica.py` | плотность, C_p, k, n, поглощение, теплообмен, термооптический коэффициент; C_p(T) и k(T) до 1500 K; вязкость по Doremus 2002 (712 кДж/моль ниже 1400 °C, 515 кДж/моль выше); T отжига, модуль Юнга; насыщение ERV из калибровки; коэффициент серости 0.92; доля поглощения CO₂-излучения 0.83 |
| `sapphire.py`, `corundum.py`, `tellurite_dioxide.py` | базовые тепловые и оптические параметры (без моделей вязкости; часть параметров помечена как требующая проверки) |

Чтобы добавить материал, создайте в `media_params/` файл с теми же переменными. Для учёта зависимости от
температуры добавьте функции `specific_heat_capacity_T(T)` и `thermal_conductivity_T(T)` (T в °C); для оценки
ERV от отжига — `viscosity(T)`, `Young_modulus`, `T_annealing`, `maximum_ERV_per_square_mm`.

`consts.py` — физические константы в единицах тепловой модели (мм, с).

---

## Примеры

Папка `examples/` содержит готовые сценарии (импорт в виде `from SNAP import ...`):

| Папка / файл | Что показывает |
|---|---|
| `Sumetsky2012.py`, `Vitullo, Sumetsky2020.py` | воспроизведение рисунков из статей по теории SNAP |
| `Mode structure/` | моды параболического, прямоугольного и произвольного потенциала |
| `two tapers/` | пропускание между двумя тейперами, туннелирование, зависимость от C² |
| `test_coupling_vs_nano_distance.py` | связь с тейпером в зависимости от зазора |
| `Heating/` | нагрев капилляра, тейперов, кварцевой трубки, сканирующее пятно CO₂-лазера, время тепловой релаксации, нагрев через сердцевину |
| `Fast scanning over the modes/` | быстрое сканирование лазера по моде с активным охлаждением |
| `Modification/` | ERV от нескольких выстрелов, влияние расфокусировки и мощности, запись параболы с заданным FSR (ТЗ, отчёт, Монте-Карло) |
| `Three-mode comb/` | пороги трёхмодового гребня, зависимость от моды накачки q₀ и положения тейпера |
| `Quantum numbers, dispersion/` | азимутальная дисперсия, в т. ч. с нагревом |
| `radial distributions/` | доля энергии моды в воздухе и в материале |
| `find SNAP params from exp/` | извлечение параметров из эксперимента |
| `proving model/` | сравнение численной модели с экспериментом |

Описание тепловой модели — в презентации `Тепловая-оптическая модель SNAP.pptx` в корне репозитория.

---

## Известные ограничения

- `SNAP_comparing_num_and_exp` и примеры в `examples/find SNAP params from exp/` требуют модуля
  `SNAP_experiment`, которого нет в репозитории. В примерах предполагается, что он отдаёт координату в мкм
  (она переводится в мм сразу после загрузки) и что его функции подгонки строят `SNAP_model.SNAP` без явного `R_0`.
- Некоторые скрипты (`AnalyzeResonancesGraphically.py`, ряд примеров) содержат абсолютные пути к данным
  на локальном диске.
- Модули структуры WGM-спектра (`QuantumNumbersStructure.py` и др.) пока используют свои единицы длины (нм/мкм).

---

## Литература

1. M. Sumetsky, "Theory of SNAP devices: basic equations and comparison with the experiment," *Opt. Express* **20**, 22537 (2012).
2. D. L. P. Vitullo, S. Zaki, D. E. Jones, M. Sumetsky, M. Brodsky, "Coupling between waveguides and microresonators: the local approach," *Opt. Express* **28**, 25908 (2020).
3. Y. Yang, M. Sumetsky, "In situ observation of slow and tunnelling light at the cutoff wavelength of an optical fiber," *Opt. Lett.* **45**, 762 (2020).
4. A. Y. Kolesnikova, I. D. Vatnik, "Theory of nonlinear whispering-gallery-mode dynamics in surface nanoscale axial photonics microresonators," *Phys. Rev. A* **108**, 033506 (2023).
5. Y. A. Demchenko, M. L. Gorodetsky, "Analytical estimates of eigenfrequencies, dispersion, and field distribution in whispering gallery resonators," *J. Opt. Soc. Am. B* **30**, 3056 (2013).
6. A. Meldrum, F. Marsiglio, "Capillary-type microfluidic sensors based on optical whispering gallery mode resonances."
7. R. H. Doremus, "Viscosity of silica," *J. Appl. Phys.* **92**, 7619 (2002).
8. M. I. Ojovan, "Viscosity and glass transition in amorphous oxides," *Adv. Condens. Matter Phys.* 2008, 1 (2008).
9. Y. Yang et al., *J. Appl. Phys.* **106**, 103106 (2009) — теплофизика кварца при высоких температурах.

---

Авторы: Илья Ватник, Аркадий (тепловой решатель), Алёна (`SNAP_MI_threshold`), Николай Апрелов
(резонансы цилиндра и капилляра).
