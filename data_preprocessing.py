import numpy as np
import pandas as pd

np.random.seed(42)
n = 1200

# Base latent segments (used only to generate realistic structure, not given to model)
true_segment = np.random.choice([0, 1, 2, 3], size=n, p=[0.25, 0.25, 0.25, 0.25])

def seg_val(base, spread, factor=1.0):
    return base[true_segment] + np.random.normal(0, spread, n) * factor

age        = seg_val(np.array([41, 33, 25, 45]), 5)
income     = seg_val(np.array([88500, 86500, 25700, 26300]), 6000)
spend_score= seg_val(np.array([17, 82, 79, 21]), 7)
gender     = np.random.choice(['Male', 'Female'], n)

annual_spend        = income * (spend_score/100) * np.random.uniform(0.8, 1.2, n)
purchase_freq       = seg_val(np.array([3, 9, 8, 2]), 1.5)
avg_basket_value     = annual_spend / (purchase_freq * 12 + 1)
online_visits_month  = seg_val(np.array([4, 15, 14, 3]), 3)
app_sessions_month   = seg_val(np.array([5, 20, 18, 4]), 4)
discount_usage_pct   = seg_val(np.array([10, 25, 70, 60]), 10)
loyalty_points       = seg_val(np.array([2000, 5000, 1200, 800]), 500)
return_rate_pct      = seg_val(np.array([2, 5, 8, 6]), 2)
email_open_rate      = seg_val(np.array([20, 55, 40, 15]), 10)
social_engagement    = seg_val(np.array([10, 70, 65, 8]), 12)
customer_tenure_yrs  = seg_val(np.array([6, 4, 1.5, 7]), 1.5)
support_tickets      = seg_val(np.array([1, 2, 3, 4]), 1)
wishlist_items        = seg_val(np.array([3, 12, 10, 2]), 3)
cart_abandon_rate     = seg_val(np.array([10, 15, 35, 30]), 8)
premium_subscription = (true_segment == 1).astype(int) * np.random.binomial(1, 0.7, n) + \
                        (true_segment == 0).astype(int) * np.random.binomial(1, 0.5, n)
category_diversity    = seg_val(np.array([4, 9, 7, 3]), 1.5)
weekend_purchase_pct  = seg_val(np.array([30, 60, 55, 25]), 10)
referrals_made        = seg_val(np.array([1, 5, 3, 0.5]), 1.5)
satisfaction_score    = seg_val(np.array([7, 9, 7.5, 6]), 1)
delivery_speed_pref   = seg_val(np.array([3, 5, 4, 2]), 1)  # 1-5 scale
ad_click_rate         = seg_val(np.array([5, 20, 18, 4]), 4)

df = pd.DataFrame({
    'CustomerID': range(1, n+1),
    'Age': age.round(0),
    'Gender': gender,
    'AnnualIncome': income.round(0),
    'SpendingScore': spend_score.clip(0,100).round(1),
    'AnnualSpend': annual_spend.round(0),
    'PurchaseFrequencyPerMonth': purchase_freq.clip(0).round(1),
    'AvgBasketValue': avg_basket_value.round(1),
    'OnlineVisitsPerMonth': online_visits_month.clip(0).round(0),
    'AppSessionsPerMonth': app_sessions_month.clip(0).round(0),
    'DiscountUsagePct': discount_usage_pct.clip(0,100).round(1),
    'LoyaltyPoints': loyalty_points.clip(0).round(0),
    'ReturnRatePct': return_rate_pct.clip(0,100).round(1),
    'EmailOpenRatePct': email_open_rate.clip(0,100).round(1),
    'SocialEngagementScore': social_engagement.clip(0,100).round(1),
    'CustomerTenureYears': customer_tenure_yrs.clip(0).round(1),
    'SupportTicketsRaised': support_tickets.clip(0).round(0),
    'WishlistItems': wishlist_items.clip(0).round(0),
    'CartAbandonRatePct': cart_abandon_rate.clip(0,100).round(1),
    'PremiumSubscription': premium_subscription.clip(0,1),
    'CategoryDiversityCount': category_diversity.clip(0).round(0),
    'WeekendPurchasePct': weekend_purchase_pct.clip(0,100).round(1),
    'ReferralsMade': referrals_made.clip(0).round(0),
    'SatisfactionScore': satisfaction_score.clip(0,10).round(1),
    'DeliverySpeedPreference': delivery_speed_pref.clip(1,5).round(0),
    'AdClickRatePct': ad_click_rate.clip(0,100).round(1),
})

df.to_csv('/home/claude/proj3/retail_customers.csv', index=False)
print(df.shape)
print(df.head())