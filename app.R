library(shiny)
library(rpart)
library(rpart.plot)

wine_data <- read.csv("Wine dataset.csv")
wine_data$class <- as.factor(wine_data$class)

predictor_choices <- setdiff(names(wine_data), "class")

ui <- fluidPage(
  titlePanel("Wine Cultivar Classification with a Decision Tree"),
  
  sidebarLayout(
    sidebarPanel(
      checkboxGroupInput(
        inputId = "predictors",
        label = "Select chemical predictors:",
        choices = predictor_choices,
        selected = c("Alcohol", "Flavanoids", "Color.intensity", "Proline")
      ),
      sliderInput(
        inputId = "maxdepth",
        label = "Maximum tree depth:",
        min = 1,
        max = 6,
        value = 3,
        step = 1
      ),
      sliderInput(
        inputId = "minsplit",
        label = "Minimum observations to split a node:",
        min = 5,
        max = 40,
        value = 10,
        step = 1
      ),
      sliderInput(
        inputId = "train_prop",
        label = "Training set proportion:",
        min = 0.5,
        max = 0.9,
        value = 0.7,
        step = 0.05
      )
    ),
    
    mainPanel(
      tabsetPanel(
        tabPanel(
          title = "Model & Interactive Tree",
          br(),
          h4(textOutput("accuracy_text")),
          plotOutput("tree_plot", height = "420px"),
          br(),
          h4("Test Set Confusion Matrix (Rows = Actual, Columns = Predicted)"),
          verbatimTextOutput("conf_matrix")
        ),
        tabPanel(
          title = "Dataset & Methodology",
          br(),
          h4("Dataset Overview"),
          p("This app uses the Wine dataset (178 observations and 14 numeric variables, including 'class' with three wine cultivars: 1, 2, and 3). Because all features are already numeric with no missing values in the standard table, minimal cleaning is required beyond converting 'class' to a factor."),
          h4("Data Science Lifecycle & Modeling Approach"),
          p("1. Problem & Data: Classify wine cultivar ('class') using chemical measurements."),
          p("2. Train/Test Split: Data is split into training and testing subsets so model accuracy is evaluated on unseen wines."),
          p("3. Decision Tree Algorithm: Recursive partitioning (rpart) chooses variable splits that reduce class impurity (measured by Gini impurity), stopping when depth or split limits are reached."),
          p("4. Interactive Exploration: Adjusting tree depth, minimum split size, predictors, or train/test split lets you see how complexity affects tree structure and test accuracy.")
        )
      )
    )
  )
)

server <- function(input, output) {
  
  split_data <- reactive({
    validate(
      need(length(input$predictors) >= 1, "Please select at least one predictor.")
    )
    set.seed(42)
    n <- nrow(wine_data)
    train_idx <- sample(seq_len(n), size = round(input$train_prop * n))
    list(
      train = wine_data[train_idx, , drop = FALSE],
      test  = wine_data[-train_idx, , drop = FALSE]
    )
  })
  
  fitted_tree <- reactive({
    req(length(input$predictors) >= 1)
    d <- split_data()
    formula_str <- paste("class ~", paste(input$predictors, collapse = " + "))
    rpart(
      formula = as.formula(formula_str),
      data = d$train,
      method = "class",
      control = rpart.control(
        maxdepth = input$maxdepth,
        minsplit = input$minsplit
      )
    )
  })
  
  output$tree_plot <- renderPlot({
    rpart.plot(
      fitted_tree(),
      main = "Decision Tree for Wine Class",
      extra = 104,
      fallen.leaves = TRUE,
      roundint = FALSE
    )
  })
  
  test_predictions <- reactive({
    d <- split_data()
    predict(fitted_tree(), newdata = d$test, type = "class")
  })
  
  output$accuracy_text <- renderText({
    d <- split_data()
    preds <- test_predictions()
    acc <- mean(preds == d$test$class)
    paste0("Test Set Accuracy: ", round(acc * 100, 1), "%")
  })
  
  output$conf_matrix <- renderPrint({
    d <- split_data()
    preds <- test_predictions()
    table(Actual = d$test$class, Predicted = preds)
  })
}

shinyApp(ui = ui, server = server)


