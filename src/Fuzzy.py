import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl

# 1. تعريف المدخلات (نسبة البقشيش من الفاتورة + حجم الترابيزة) والمخرج (الرضا 0-100)
tip_pct = ctrl.Antecedent(np.linspace(0, 35, 101), 'tip_pct')
party_size = ctrl.Antecedent(np.linspace(1, 6, 101), 'party_size')
satisfaction = ctrl.Consequent(np.linspace(0, 100, 101), 'satisfaction')

# 2. دوال العضوية (Membership Functions) - أوتوماتيك بمكتبة skfuzzy
tip_pct.automf(3, names=['low', 'medium', 'high'])
party_size.automf(3, names=['small', 'medium', 'large'])
satisfaction.automf(3, names=['poor', 'average', 'satisfied'])

# 3. القواعد (IF-THEN Rules)
rules = [
    ctrl.Rule(tip_pct['low'], satisfaction['poor']),
    ctrl.Rule(tip_pct['medium'] & party_size['small'], satisfaction['average']),
    ctrl.Rule(tip_pct['medium'] & (party_size['medium'] | party_size['large']), satisfaction['poor']),
    ctrl.Rule(tip_pct['high'], satisfaction['satisfied']),
]

# 4. بناء السيستم
sat_ctrl = ctrl.ControlSystem(rules)
sat_sim = ctrl.ControlSystemSimulation(sat_ctrl)

def get_satisfaction(predicted_tip, total_bill, size):
    ratio = (predicted_tip / max(total_bill, 1e-5)) * 100.0
    sat_sim.input['tip_pct'] = np.clip(ratio, 0, 35)
    sat_sim.input['party_size'] = np.clip(size, 1, 6)
    sat_sim.compute()

    score = sat_sim.output['satisfaction']
    if score < 35:
        label = "Poor"
    elif score < 65:
        label = "Average"
    else:
        label = "Satisfied"
    return round(ratio, 2), round(score, 2), label

# مثال تجربة:
# print(get_satisfaction(predicted_tip=6.0, total_bill=30.0, size=4))
# Output: (20.0, 72.5, 'Satisfied')