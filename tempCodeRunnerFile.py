except ValueError:
        return render_template("index.html", prediction="Invalid input! Please enter numbers only.")
    except Exception as e:
        return render_template("index.html", prediction=f"Error: {str(e)}")