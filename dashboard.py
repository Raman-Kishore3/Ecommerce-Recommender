import streamlit as st
from recommender import api_get_recommendations

st.title("E-commerce Product Recommender Dashboard")
st.write("Enter a user ID to get personalized product recommendations.")

user_id = st.number_input("User ID", min_value=1, step=1)

if st.button("Get Recommendations"):
    if user_id:
        recommendations = api_get_recommendations(int(user_id), num_recs=3)
        if recommendations:
            st.success("Here are your recommendations:")
            for rec in recommendations:
                st.subheader(f"{rec['name']} ({rec['category']})")
                st.write(f"**Description:** {rec['description']}")
                st.write(f"**Why this product?** {rec['explanation']}")
                st.write("---")
        else:
            st.warning("No recommendations available for this user. Try a different user ID.")
    else:
        st.error("Please enter a valid user ID.")

st.write("**Note:** Use user IDs 1-3 for the sample data. Add more data to the `interactions` table in `recommender.py` for better results.")