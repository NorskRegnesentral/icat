__author__      = "Anders U. Waldeland"
__copyright__   = "Copyright 2025, Norsk Regnesentral"

import argparse
import os

import flask
import numpy as np

from dash import dcc
from dash import html
from dash_extensions.enrich import Output, DashProxy, Input, State, ALL, MultiplexerTransform, MATCH

from icat.data import ImageClusterData
from icat.utils import downsample_to_N
from icat.view import get_dropdown_options_for_labels, html_for_visible_images, css_for_image_border, \
    STATIC_IMAGE_ROUTE, DEFAULT_COLORS, get_scatter_plot_fig


def run_icat(file, classes = [], colors=None, replace_path=None, replace_part=None, max_selected = 200, port=8030, host='localhost', label_file=None, max_imgs = None):
    """Launch the ICAT Dash application for visualising image clusters."""
    ################################################################################
    # Initialize data-object

    #Open data
    cluster_file = np.load(file)

    if type(label_file) == str:
        with open(label_file) as f:
            label_file = f.readlines()

    #Check input
    assert 'files' in cluster_file, 'Could not find "files" in {}'.format(file)
    assert 'xy' in cluster_file, 'Could not find "xy" in {}'.format(file)
    # assert len(cluster_file['files']) == cluster_file['xy'].shape[0], 'there was a miss match between the length of "files" ({}) and the first shape component of "xy" {}'.format(len(cluster_file['files']), cluster_file['xy'].shape)


    image_paths = cluster_file['files']
    xy = cluster_file['xy']
    del cluster_file

    if max_imgs is not None:
        if isinstance(max_imgs, str):
            max_imgs = int(max_imgs)
        if len(image_paths)>max_imgs:
            N = len(image_paths)//max_imgs
            image_paths = image_paths[::N]
            xy = xy[::N,:]
    elif len(image_paths)>100000:
        print('WARNING: icat may be slow with many images ({}), consider using the max_imgs argument'.format(len(image_paths)))

    # image_paths = [f.split('/')[-1] for f in image_paths]

    if replace_path is not None and not os.path.isdir(replace_path):
        raise Exception('Could not find folder {}'.format(replace_path))

    if replace_path is not None and replace_part is None:
        replace_path += '/'
        replace_path = replace_path.replace('//','/')
        image_paths = [f.split('/')[-1] for f in image_paths]
        image_paths = [os.path.join(replace_path, f) for f in image_paths]
    elif replace_path is not None and replace_part is not None:
        replace_path += '/'
        replace_path = replace_path.replace('//', '/')
        replace_part += '/'
        replace_part = replace_part.replace('//', '/')
        image_paths = [f.replace(replace_part, replace_path) for f in image_paths]

    files_that_can_be_found = [os.path.isfile(f) for f in image_paths]
    if np.mean(files_that_can_be_found) == 0:
        raise FileNotFoundError('Could not find files. Eg. {}'.format(image_paths[0]))



    if np.mean(files_that_can_be_found)!=1:
        print('WARNING: could not find all files - ICAT will ignore those that are missing - {} of {} files found'.format(np.sum(files_that_can_be_found), len(files_that_can_be_found)))
        inds = np.where(files_that_can_be_found)[0]
        xy = xy[inds,:]
        image_paths = [image_paths[i] for i in inds]


    # State for this session
    global data, image_zoom_value,  selected_class, all_is_selected, category_to_show, scatter_plot, size_labelled, size_unlabelled
    data = ImageClusterData(image_paths, xy[:, 0],  xy[:, 1], classes, label_file)
    image_zoom_value = 100
    selected_class = None
    all_is_selected = False
    category_to_show = -2 #==all
    size_labelled = 6
    size_unlabelled = 4
    app = DashProxy(__name__, prevent_initial_callbacks=True, transforms=[MultiplexerTransform()])

    app.scripts.config.serve_locally = True
    app.css.config.serve_locally = True

    ##############################################################################
    # LAYOUT OF WEBPAGE
    scatter_plot_figure = get_scatter_plot_fig(data, category_to_show, size_labelled, size_unlabelled, colors, None)

    app.layout = html.Div(children=[

        html.Div([
            html.Div(
                [
                    html.Div(['Zoom: 100%'],id='slider-text', style={'textAlign': 'center'}),
                    dcc.Slider(
                        id='im-size-slider',
                        min=0,
                        max=400,
                        step=0.5,
                        value=image_zoom_value,
                    ),
                ], style={'width':'30%'}
            ),
            html.Div(
                [
                    html.Button('Download labels', id='download_button'),
                    dcc.Download(id="download-text"),
                    html.Button('Select/Un-select all', id='select_all_button'),
                    html.Div(
                        [
                            html.Button('Label selected as:', id='label_button'),
                        dcc.Dropdown(
                            id='label_list',
                            options=get_dropdown_options_for_labels(data.classes),
                            clearable=False,
                            value=data.classes[0] if len(data.classes) else None,

                            )
                        ],
                        style={'float': 'right',  'width': '40%'}
                    ),
                ], hidden= len(data.classes)==0,#Hide this part if no labels are provided
            ),
            html.Div( [ html.Plaintext(c, style={'color':colors[i% len(colors)], 'width': str(int(50//len(data.classes)))+'%', 'margin':'2px'}) for i,c in enumerate(data.classes)])
        ],
            style={'width': "49%", 'float': 'right'}
        ),

        html.Div([
            html.Div([
                html.Img(src='/static/logo.png', width=200, style={'display':'inline-block', 'float': 'bottom'}),
                html.H1(children='iCAT - image Cluster Analysis Tool', style={'display':'inline-block', 'margin-left':20,'float': 'center'}),
                ],style={'white-space':'nowrap'}),

            html.Div(
                [
                    dcc.Graph(
                        id='scatter_plot',
                        figure=scatter_plot_figure, style={'height':'80vh'}),

                    html.Div([
                        html.Div(
                            [
                                html.Div(['Size labelled: {}'.format(size_unlabelled)], id='size-labelled-text',
                                         style={'textAlign': 'center'}),
                                dcc.Slider(
                                    id='size_labelled',
                                    min=1,
                                    max=20,
                                    step=1,
                                    value=size_labelled,
                                ),
                            ], style={'width': '20%', 'float': 'left'}
                        ),

                        html.Div(
                            [
                                html.Div(['Size un-labelled: {}'.format(size_unlabelled)], id='size-unlabelled-text',
                                         style={'textAlign': 'center'}),
                                dcc.Slider(
                                    id='size_unlabelled',
                                    min=1,
                                    max=20,
                                    step=1,
                                    value=size_unlabelled,
                                ),
                            ], style={'width': '20%', 'float': 'left'}
                        ),
                    ]),
                    html.Button('Refresh scatter plot', id='update_scatter_plot_button', style={'float':'left'}),
                    html.Div(
                        [
                            dcc.Dropdown(
                        id='show_list',
                        options=[{'label': l, 'value': i-2}  for i,l in enumerate(['Show all', 'Unlabelled only'] + [v +' only' for v in data.classes])] ,
                        clearable=False,
                        value=-2,
                    )], style={'width': '20%', 'float': 'left'}),

                ],
                style={'width': '49%', 'float': 'left'}
            ),

            html.Div(
                [

                    html.Div(id='image_field')
                ],
                style={'width': '49%', 'height':'80vh', 'float': 'right', 'overflow-y': 'scroll'}
            ),
        ]),
        # DeferScript(src='/static/select_lasso.js') #This cause lasso.js being reloaded every 5 s - shoul only run once
    ], style={'margin': 0, 'width':'100%','height': '100%','overflow': 'hidden'})

    #app.scripts.append_script(lasso_select_script)
    ##############################################################################
    # CALLBACKS ON GUI INTERACTION
    # STATE variables for GUI


    #Select points in scatter
    @app.callback(
        Output('image_field', 'children'),
        Input('scatter_plot', 'selectedData'),
        State({'role': 'img', 'index': ALL}, 'id'),
        prevent_initial_call = True,

    )
    def points_marked_in_cluster(marked_scatter_points, ids):
        """Update displayed images when points are selected in the scatter plot."""
        # Returns
        # - html for images that should be displayed
        # - css for border around images
        global data, all_is_selected
        data.unselect_all()
        all_is_selected = False

        if marked_scatter_points is None:
            return '', [None] * len(ids)


        indexes_of_marked = [int(data.inds_of_imgs_in_scatter[p['pointNumber']]) for p in marked_scatter_points['points']]
        indexes_of_marked = downsample_to_N(indexes_of_marked, max_selected, random=True)


        all_is_selected = True
        data.select_img(indexes_of_marked)

        print('Selected {} points in scatter.'.format(len(indexes_of_marked)))

        return html_for_visible_images(indexes_of_marked, data, image_zoom_value, category_to_show, colors)


    # On size_labelled-slider value change
    @app.callback(
        Input('size_unlabelled', 'value'),
        Output('size-unlabelled-text', 'children'),
    )
    def change_value_size_unlabelled(value):
        """Adjust size of unlabelled points from slider input."""
        global size_unlabelled
        print('Changing zoom value to {}'.format(value))
        size_unlabelled = value
        return 'Size un-labelled: ' + str(int(value))

    # On size_un-labelled-slider value change
    @app.callback(
        Input('size_labelled', 'value'),
        Output('size-labelled-text', 'children'),
    )
    def change_value_size_labelled(value):
        """Adjust size of labelled points from slider input."""
        global size_labelled
        print('Changing zoom value to {}'.format(value))
        size_labelled = value
        return 'Size labelled: ' + str(int(value))

    # Update scatter-plot
    @app.callback(
        Output('scatter_plot', 'figure'),
        Output('image_field', 'children'),
        Input('update_scatter_plot_button', 'n_clicks'),
        prevent_initial_call = True,
    )
    def update_scatterplot(n_clicks):
        """Refresh scatter plot and clear current selection."""
        data.unselect_all()
        return get_scatter_plot_fig(data, category_to_show, size_labelled, size_unlabelled, None), html_for_visible_images([], data, image_zoom_value, category_to_show, colors)




    # On show_all dropdown-menu change
    @app.callback(
                Output('image_field', 'children'),
                Output('scatter_plot', 'figure', allow_duplicate=True),
                  Input('show_list', 'value'))
    def show_category(value):
        """Filter images by category and update views."""
        global category_to_show
        category_to_show = value
        data.unselect_all()
        return html_for_visible_images([], data, image_zoom_value, category_to_show, colors), get_scatter_plot_fig(data, category_to_show, size_labelled, size_unlabelled, None)


    # On image click
    @app.callback(
        Output({'role': 'img', 'index': MATCH}, 'style'),
        [Input({'role': 'img', 'index': MATCH}, 'n_clicks')],
        State({'role': 'img', 'index': MATCH}, 'id'),
        prevent_initial_call=True,
    )
    def image_onclick(n_clicks, image_element):
        """Update styling when an image thumbnail is clicked."""
        # On click on image return
        # - CSS for image
        print('Clicked on an image')
        index = image_element['index']

        data.update_if_img_was_clicked(index, n_clicks)

        image_css = css_for_image_border(
            data.get_class_label(index),
            data.is_img_selected(index),
            colors
        )
        print('SEND')
        return image_css


    # On image-slider value change
    @app.callback(
        [Output('slider-text', 'children'),
        Output('image_field', 'children')],
        Input('im-size-slider', 'value'),
        State({'role': 'img', 'index': ALL}, 'id'),
    )
    def display_value(value,image_elements):
        """Update zoom level for images and refresh display."""
        global image_zoom_value, visible_imgs
        print('Changing zoom value to {}'.format(value))
        image_zoom_value = value

        indexes = [i['index'] for i in image_elements]
        return 'Zoom: ' + str(value) + '%', html_for_visible_images(indexes, data, image_zoom_value, category_to_show, colors)



    # On label_list dropdown-menu change
    @app.callback(Output('label_list', 'value'),
                  Input('label_list', 'value'))
    def set_selected_class(value):
        """Store the currently selected class from the dropdown."""
        print('Setting selected class to {}'.format(value))
        global selected_class
        selected_class = value
        return value


    # On label_selected button click
    @app.callback(Output('image_field', 'children'),
                  Input('label_button', 'n_clicks'),
                  State({'role': 'img', 'index': ALL}, 'id'),
                  prevent_initial_call=True,
                  )
    def set_selected_class(n_clicks, image_elements):
        """Apply the chosen class label to selected images."""
        global selected_class
        indexes = [ie['index'] for ie in image_elements]
        print('Setting label', selected_class, 'for', indexes)
        if not len(indexes) or selected_class is None:
            return []

        data.set_class_of_selected(selected_class)
        data.unselect_all()
        all_is_selected = False

        indexes = [p['index'] for p in image_elements]
        return html_for_visible_images(indexes, data, image_zoom_value, category_to_show, colors)


    # On select/unselect
    @app.callback(Output('image_field', 'children'),
                  Input('select_all_button', 'n_clicks'),
                  State({'role': 'img', 'index': ALL}, 'id'),
                  )
    def toggle_all_selected(n_clicks, image_elements):
        """Toggle selection for all currently displayed images."""
        print('toggle_all_selected')
        indexes = [ie['index'] for ie in image_elements]

        global all_is_selected
        if all_is_selected:
            all_is_selected = False
            data.unselect_all()
        else:
            all_is_selected = True
            indexes = [ie['index'] for ie in image_elements]
            data.select_img(indexes)

        return html_for_visible_images(indexes, data, image_zoom_value, category_to_show, colors)





    @app.callback(
        Output("download-text", "data"),
        Input("download_button", "n_clicks"),
        prevent_initial_call=True,
    )
    def func(n_clicks):
        """Prepare label data for download."""
        return dict(content='\n'.join(data.get_labels()), filename="labels.txt")

    # Function that serves files to webpage
    # Be *very* careful here - you don't want to serve arbitrary files
    # from your computer or server
    allowed_files_to_upload = [f.split('/')[-1] for f in data.path_to_images]
    @app.server.route('{}<file>'.format(STATIC_IMAGE_ROUTE))
    def serve_files(file):
        """Serve permitted static files such as images and resources."""
        print('Client asking for:', file)
        if file == 'select_lasso.js':
            print('serving select_lasso.js')
            return flask.send_from_directory(os.path.join(os.path.dirname(__file__),'res'), 'select_lasso.js')
        if file == 'logo.png':
            return flask.send_from_directory(os.path.join(os.path.dirname(__file__), 'res'), 'logo.png')
        elif file.split('/')[-1] in allowed_files_to_upload:
            ind = allowed_files_to_upload.index(file.split('/')[-1])
            path = data.path_to_images[ind]
            return flask.send_from_directory(os.path.dirname(path), file.split('/')[-1])
        else:
            raise Exception('"{}" is excluded from the allowed static files'.format(file))


    app.run(debug=True, port=port, host=host)

##


def main(argv=None):
    """Parse command-line arguments and start the ICAT application."""
    parser = argparse.ArgumentParser(description='ICAT - Image Cluster Annotation Tool')
    optionalNamed = parser.add_argument_group('Required arguments')
    optionalNamed.add_argument(
        '-f',
        '--file',
        help='A npz-file with two fields "xy", "files". "xy" should be a Nx2 array of floats with positions of the images in cluster space. The last should be a array of strings with path to the images.',
        required=True
    )
    optionalNamed = parser.add_argument_group('Optional arguments')
    optionalNamed.add_argument(
        '-c',
        '--classes',
        help='A comma separated list of classes (required for labelling)',
        default =[],
        required=False)

    optionalNamed.add_argument(
        '-co',
        '--colors',
        help='A comma separated list of HTML color names or hex values, in the same order as the classes',
        default = DEFAULT_COLORS,
        required=False)

    optionalNamed.add_argument(
        '-r',
        '--replace_path',
        help='Replaces the path to the folder of the images.',
        default=None,
        required=False)

    optionalNamed.add_argument(
        '-rp',
        '--replace_part',
        help='If this is provided (and --replace_path is provided) only this part of the paths will be replaced with replace_path ',
        default=None,
        required=False)

    optionalNamed.add_argument(
        '-n' ,
        '--max_selected',
        help='How many images should be displayed at once (a large number here will make icat sluggish)',
        default=200,
        required=False)

    optionalNamed.add_argument(
        '-p' ,
        '--port',
        help='Port',
        default=8030,
        required=False)

    optionalNamed.add_argument(
        '-host' ,
        '--host',
        help='Host server [default "localhost"]',
        default='localhost',
        required=False)

    optionalNamed.add_argument(
        '-l' ,
        '--label_file',
        help='label-file with existing labels (format: each line is the path to one image and the class number separated by semi-colon: "PATH_TO_FILE; CLASS_NUMBER")',
        default=None,
        required=False)

    optionalNamed.add_argument(
        '-mi',
        '--max_imgs',
        help='icat will limit the number of images if this is provided',
        default=None,
        required=False)


    args = parser.parse_args(argv)

    run_icat(
        args.file,
        classes=[] if args.classes == [] else args.classes.split(','),
        colors=args.colors.split(','),
        replace_path=args.replace_path,
        replace_part=args.replace_part,
        max_selected=args.max_selected,
        port=args.port,
        host=args.host,
        label_file=args.label_file,
        max_imgs=args.max_imgs,
    )


if __name__ == "__main__":
    main()
