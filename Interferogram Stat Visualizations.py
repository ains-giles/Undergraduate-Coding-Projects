import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

'''
control data eqs - original start date

Correlation Mean is y = -0.057 * ln(x + -11.739) + 0.668
Correlation Median is y = -0.061 * ln(x + -11.885) + 0.665

Wrapped Phase Mean is y = -0.064 * ln(x + 4.479) + 0.399
Wrapped Phase Median is y = -0.110 * ln(x + -1.719) + 0.686

control data eqs - april 21

Correlation Mean is y = -0.208 * ln(x + -1.127) + 1.409
Correlation Median is y = -0.218 * ln(x + -0.855) + 1.446

Wrapped Phase Mean is y = -0.260 * ln(x + -0.355) + 1.409
Wrapped Phase Median is y = -0.310 * ln(x + 4.438) + 1.734

new control area eqs - april 21

Correlation Mean is y = -0.762 * ln(x + 168.491) + 4.992
Correlation Median is y = -0.965 * ln(x + 229.371) + 6.339

Wrapped Phase Mean is y = -0.168 * ln(x + -5.989) + 0.812
Wrapped Phase Median is y = -0.155 * ln(x + -5.995) + 0.78

new control area eqs - ap 21 to dec 22

Correlation Mean is y = 336.622 * ln(x + 286398.519) + -4230.065
Correlation Median is y = 472.692 * ln(x + 350512.396) + -6035.330

Wrapped Phase Mean is y = 2.237 * ln(x + 4257.642) + -18.619
Wrapped Phase Median is y = 2.366 * ln(x + 3946.895) + -19.447

###############################################################################
control area eqs - april 21 to dec 13 fit

Correlation Mean is y = -0.182 * ln(x + 44.838) + 1.716
Correlation Median is y = -0.194 * ln(x + 68.552) + 1.846

Wrapped Phase Mean is y = -0.994 * ln(x + 186.685) + 5.923
Wrapped Phase Median is y = -1.719 * ln(x + 167.035) + 10.083

###############################################################################
control area eqs - april 21 to dec 13 dual fit

Correlation Mean Fire Fit is y = -0.204 * ln(x + 56.501) + 1.845
Correlation Median Fire Fit is y = -0.233 * ln(x + 93.663) + 2.081
Correlation Mean Rain/Control Fit is y = -0.026 * ln(x + -251.999) + 0.555
Correlation Median Rain/Control Fit is y = -0.033 * ln(x + -251.999) + 0.556

Wrapped Phase Mean Fire Fit is y = -0.946 * ln(x + 175.624) + 5.614
Wrapped Phase Median Fire Fit is y = -1.789 * ln(x + 176.206) + 10.537
Wrapped Phase Mean Rain/Control Fit is y = 0.082 * ln(x + -247.152) + -0.462
Wrapped Phase Median Rain/Control Fit is y = 0.331 * ln(x + -131.507) + -2.050


'''

csv = '/Volumes/Untitled/GEOL399/interferograms/palisades data/apr21-dec21/palisades_ifg_apr21_dec21_fire.csv'  #control/palisades_ifg_apr21_dec21_control_stats.csv

x_col = "delta_t_days"


# column names
corr_mean   = "corr_mean"
corr_median = "corr_median"
corr_std   = "corr_std"

wrapped_mean = "wrapped_mean"
wrapped_median = "wrapped_median"
wrapped_std = "wrapped_std"


def log_fit_curvefit(x, y): #n_points = 19
    
    order = np.argsort(x) #sorts x values so lowest delta t is first points
    x = x[order]
    y = y[order]

    #removing nan values before fitting
    valid = np.isfinite(x) & np.isfinite(y)
    x = x[valid]
    y = y[valid]

    x_fit = x
    y_fit = y
    
    if len(x_fit) < 3:
        return None, None, None, None, None
    
    def model(x, a, b, c):
        return a * np.log(x + b) + c

    #b has to stay greater than -min(x), otherwise log(x+b) breaks
    min_b = -np.min(x_fit) + 0.001

    p0 = [-0.1, abs(min_b) + 10, np.nanmean(y_fit)]

    try:
        popt, pcov = curve_fit(
            model,
            x_fit,
            y_fit,
            p0=p0,
            bounds=([-np.inf, min_b, -np.inf], [np.inf, np.inf, np.inf]),
            maxfev=50000
        )
    except RuntimeError:
        print("Log fit failed, plotting raw points without fit line.")
        return None, None, None, None, None

    a, b, c = popt
    print(f"Optimized parameters (a, b, c): {popt}")
    
    x_line = np.linspace(x_fit.min(), x_fit.max(), 300)
    y_line = model(x_line, a, b, c)
    
    return a, b, c, x_line, y_line

def format_log_eq(name, a, b, c):
    return f"{name} is y = {a:.3f} * ln(x + {b:.3f}) + {c:.3f}"

def plot_stats(df, mean_col, median_col, std_col, label, out_name, remove_background=True, dual_fit=True, dual_background_remove=True, rain_event_date=pd.Timestamp("2021-12-13"), fire_event_date=pd.Timestamp("2021-05-14")):

    x = df[x_col].values
    y_mean = df[mean_col].values
    y_median = df[median_col].values
    y_std = df[std_col].values
    months = df["month"].values
    month_dates = pd.to_datetime(months, errors="coerce")
    
    if remove_background:
        #subtracting off expected background decorrelation from control data

        if label == "Correlation":
            mask = x > 0  #need x values valid for both correlation control log equations
            x = x[mask]
            y_mean = y_mean[mask]
            y_median = y_median[mask]
            y_std = y_std[mask]
            months = months[mask]
            month_dates = month_dates[mask]
    
            if dual_background_remove:
    
                #split into pre-rainfall fire regime and post-rainfall recovery regime
                pre_rain = month_dates < rain_event_date
                post_rain = month_dates >= rain_event_date
    
                control_mean = np.full_like(x, np.nan, dtype=float)
                control_median = np.full_like(x, np.nan, dtype=float)
    
                #fire/pre-rainfall fit
                control_mean[pre_rain] = -0.204 * np.log(x[pre_rain] + 56.501) + 1.845
                control_median[pre_rain] = -0.233 * np.log(x[pre_rain] + 93.663) + 2.081
    
                #rainfall/post-rainfall fit
                control_mean[post_rain] = -0.026 * np.log(x[post_rain] + -251.999) + 0.555
                control_median[post_rain] = -0.033 * np.log(x[post_rain] + -251.999) + 0.556
    
            else:
    
                #control_mean = -0.057 * np.log(x + -11.739) + 0.668 #og data
                #control_median = -0.061 * np.log(x + -11.885) + 0.665
    
                control_mean =  -0.182 * np.log(x + 44.838) + 1.716 #control area fitted to dec 13
                control_median = -0.194 * np.log(x + 68.552) + 1.846
    
        elif label == "Wrapped Phase":
            mask = x > -1.719 #need x values valid for both wrapped phase control log equations
            x = x[mask]
            y_mean = y_mean[mask]
            y_median = y_median[mask]
            y_std = y_std[mask]
            months = months[mask]
            month_dates = month_dates[mask]
            
            month_dates = pd.to_datetime(months, errors="coerce")
    
            if dual_background_remove:
    
                #split into pre-rainfall fire regime and post-rainfall recovery regime
                pre_rain = month_dates < rain_event_date
                post_rain = month_dates >= rain_event_date
    
                control_mean = np.full_like(x, np.nan, dtype=float)
                control_median = np.full_like(x, np.nan, dtype=float)
    
                #fire/pre-rainfall fit
                control_mean[pre_rain] = -0.946 * np.log(x[pre_rain] + 175.624) + 5.614
                control_median[pre_rain] = -1.789 * np.log(x[pre_rain] + 176.206) + 10.537
    
                #rainfall/post-rainfall fit
                control_mean[post_rain] = 0.082 * np.log(x[post_rain] + -247.152) + -0.462
                control_median[post_rain] = 0.331 * np.log(x[post_rain] + -131.507) + -2.050
    
            else:
    
                #control_mean = -0.064 * np.log(x + 4.479) + 0.399
                #control_median = -0.110 * np.log(x + -1.719) + 0.686
    
                control_mean = -0.994 * np.log(x + 186.685) + 5.923
                control_median = -1.719 * np.log(x + 167.035) + 10.083

        y_mean = y_mean - control_mean #background-adjusted mean
        y_median = y_median - control_median #background-adjusted median
        
    '''
    if remove_background:
        #subtracting off expected background decorrelation from control data
        if label == "Correlation":
            mask = x > 0  #need x values valid for both correlation control log equations
            x = x[mask]
            y_mean = y_mean[mask]
            y_median = y_median[mask]
            y_std = y_std[mask]
            months = months[mask]

            #control_mean = -0.057 * np.log(x + -11.739) + 0.668 #og data
            #control_median = -0.061 * np.log(x + -11.885) + 0.665
            
            
            control_mean =  -0.182 * np.log(x + 44.838) + 1.716 #control area fitted to dec 13
            control_median = -0.194 * np.log(x + 68.552) + 1.846

        elif label == "Wrapped Phase":
            mask = x > -1.719 #need x values valid for both wrapped phase control log equations
            x = x[mask]
            y_mean = y_mean[mask]
            y_median = y_median[mask]
            y_std = y_std[mask]
            months = months[mask]

            #control_mean = -0.064 * np.log(x + 4.479) + 0.399
            #control_median = -0.110 * np.log(x + -1.719) + 0.686
            
            control_mean = -0.994 * np.log(x + 186.685) + 5.923
            control_median = -1.719 * np.log(x + 167.035) + 10.083

        y_mean = y_mean - control_mean #background-adjusted mean
        y_median = y_median - control_median #background-adjusted median
    
    fit_cutoff = pd.Timestamp("2021-12-13")

    #convert month strings back to datetime
    month_dates = pd.to_datetime(months, errors="coerce")

    #mask for fitting only pre-precipitation event
    fit_mask = month_dates <= fit_cutoff
    
    #data used ONLY for fitting
    x_fit = x[fit_mask]
    y_mean_fit = y_mean[fit_mask]
    y_median_fit = y_median[fit_mask]

    #compute fit using truncated dataset
    a_log_mean, b_log_mean, c_log_mean, _, _ = log_fit_curvefit(x_fit, y_mean_fit)
    a_log_med, b_log_med, c_log_med, _, _ = log_fit_curvefit(x_fit, y_median_fit)

    #apply fitted equation to ENTIRE time series

    x_log_mean = np.linspace(x.min(), x.max(), 300)
    y_log_mean = a_log_mean * np.log(x_log_mean + b_log_mean) + c_log_mean
    
    x_log_med = np.linspace(x.min(), x.max(), 300)
    y_log_med = a_log_med * np.log(x_log_med + b_log_med) + c_log_med
    
    #a_mean, b_mean, x_line_mean, y_line_mean = exp_fit(x, y_mean) #fit mean
    #a_med, b_med, x_line_med, y_line_med = exp_fit(x, y_median) #fit median
    #a_log_mean, b_log_mean, c_log_mean, x_log_mean, y_log_mean = log_fit_curvefit(x, y_mean) #n_points=19
    #a_log_med, b_log_med, c_log_med, x_log_med, y_log_med = log_fit_curvefit(x, y_median) #n_points=19

    '''

    if dual_fit:
        #fire/primary recovery fit before rainfall disturbance
        fire_fit_mask = month_dates < rain_event_date
    
        x_fire_fit = x[fire_fit_mask]
        y_mean_fire_fit = y_mean[fire_fit_mask]
        y_median_fire_fit = y_median[fire_fit_mask]
    
        a_fire_mean, b_fire_mean, c_fire_mean, x_fire_line_mean, y_fire_line_mean = log_fit_curvefit(x_fire_fit, y_mean_fire_fit)
    
        a_fire_med, b_fire_med, c_fire_med, x_fire_line_med, y_fire_line_med = log_fit_curvefit(x_fire_fit, y_median_fire_fit)
    
        #rainfall/control recovery fit after rainfall disturbance
        rain_fit_mask = month_dates >= rain_event_date
    
        x_rain_fit = x[rain_fit_mask]
        y_mean_rain_fit = y_mean[rain_fit_mask]
        y_median_rain_fit = y_median[rain_fit_mask]
    
        a_rain_mean, b_rain_mean, c_rain_mean, x_rain_line_mean, y_rain_line_mean = log_fit_curvefit(x_rain_fit, y_mean_rain_fit)
    
        a_rain_med, b_rain_med, c_rain_med, x_rain_line_med, y_rain_line_med = log_fit_curvefit(x_rain_fit, y_median_rain_fit)
    
    else:
        #original single-fit behavior
        a_fire_mean, b_fire_mean, c_fire_mean, x_fire_line_mean, y_fire_line_mean = log_fit_curvefit(x, y_mean)
    
        a_fire_med, b_fire_med, c_fire_med, x_fire_line_med, y_fire_line_med = log_fit_curvefit(x, y_median)
    
        x_rain_line_mean = None
        y_rain_line_mean = None
        x_rain_line_med = None
        y_rain_line_med = None
        
    fire_mean_eq = format_log_eq(f"{label} Mean Fire Fit", a_fire_mean, b_fire_mean, c_fire_mean)
    fire_med_eq = format_log_eq(f"{label} Median Fire Fit", a_fire_med, b_fire_med, c_fire_med)

    print(fire_mean_eq)
    print(fire_med_eq)

    if dual_fit:
        rain_mean_eq = format_log_eq(f"{label} Mean Rain/Control Fit", a_rain_mean, b_rain_mean, c_rain_mean)
        rain_med_eq = format_log_eq(f"{label} Median Rain/Control Fit", a_rain_med, b_rain_med, c_rain_med)

        print(rain_mean_eq)
        print(rain_med_eq)
    
    month_ticks = {}
    for m, xt in zip(months, x):
        if m not in month_ticks:
            month_ticks[m] = xt
    tick_positions = list(month_ticks.values())
    tick_labels = list(month_ticks.keys())
    
    #plotting

    fig, axes = plt.subplots(figsize=(20,20), nrows=2, sharex= True, layout='constrained')
    ax0, ax1 = axes
    
    ax0.scatter(x, y_mean)
    ax0.errorbar(x, y_mean, yerr=y_std, fmt='o', color = 'black', label = "std dev")
    
    ax0.text(0.05, 0.16, f"Fire: y = {a_fire_mean:.3f} * ln(x + {b_fire_mean:.3f}) + {c_fire_mean:.3f}", transform=ax0.transAxes)
    
    ax1.scatter(x, y_median)
    ax1.errorbar(x, y_median, yerr=y_std, fmt='o', color='black', label='std dev')

    if dual_fit:
        ax0.text(0.05, 0.08, f"Rain/Control: y = {a_rain_mean:.3f} * ln(x + {b_rain_mean:.3f}) + {c_rain_mean:.3f}", transform=ax0.transAxes)
    
    ax1.text(0.05, 0.16, f"Fire: y = {a_fire_med:.3f} * ln(x + {b_fire_med:.3f}) + {c_fire_med:.3f}", transform=ax1.transAxes)
    
    if dual_fit:
        ax1.text(0.05, 0.08, f"Rain/Control: y = {a_rain_med:.3f} * ln(x + {b_rain_med:.3f}) + {c_rain_med:.3f}", transform=ax1.transAxes)
    
    if x_fire_line_mean is not None:
        ax0.plot(x_fire_line_mean, y_fire_line_mean, color="firebrick", label="Fire recovery fit before rainfall")

    if dual_fit and x_rain_line_mean is not None:
        ax0.plot(x_rain_line_mean, y_rain_line_mean, color="dodgerblue", linestyle="--", label="Rainfall recovery fit after Dec 13")
    
    if x_fire_line_med is not None:
        ax1.plot(x_fire_line_med, y_fire_line_med, color="firebrick", label="Fire recovery fit before rainfall")

    if dual_fit and x_rain_line_med is not None:
        ax1.plot(x_rain_line_med, y_rain_line_med, color="dodgerblue", linestyle="--", label="Rainfall recovery fit after Dec 13")
    
    rain_x = x[month_dates >= rain_event_date].min()
    fire_x = x[month_dates >= fire_event_date].min()

    for ax in [ax0, ax1]:
        ax.axvline(rain_x, color="skyblue", linestyle=":", label="12/13/21 rainfall event")
        ax.axvline(fire_x, color="salmon", linestyle=":", label="5/24/21 Palisades Fire ignition")
        
    ax0.legend()
    ax0.set_ylabel(label)
    ax0.set_title(f"{label} Mean")

    ax1.set_xticks(tick_positions)
    ax1.set_xticklabels(tick_labels, rotation=45)
    ax1.legend()
    ax1.set_ylabel(label)
    ax1.set_title(f"{label} Median")

    plt.tight_layout()
    
    plt.savefig(out_name, dpi=300)
    plt.show()


def main():
    df = pd.read_csv(csv)
    dual_fit = True #set to false if you only want fire fitting
    rain_event_date = pd.Timestamp("2021-12-13")
    fire_event_date = pd.Timestamp("2021-05-14")
    remove_background = True #set to False if you want raw values without background removal
    dual_background_remove = True #set to False if you want raw values without background removal for both fire and rainfall fit

    plot_stats(df, corr_mean, corr_median, corr_std, "Correlation",   "corr_vs_delta_t.png", remove_background=remove_background, dual_fit=dual_fit, dual_background_remove=dual_background_remove, rain_event_date=rain_event_date, fire_event_date=fire_event_date)
    plot_stats(df, wrapped_mean, wrapped_median, wrapped_std, "Wrapped Phase", "wrapped_vs_delta_t.png", remove_background=remove_background, dual_fit=dual_fit, dual_background_remove=dual_background_remove, rain_event_date=rain_event_date, fire_event_date=fire_event_date)

if __name__ == "__main__":
    main()
